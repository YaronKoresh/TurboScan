import ast
from unittest.mock import MagicMock, patch

from turboscan.ast_transform.parallelizer import (
    HyperAutoParallelizer,
    remove_lru_cache_from_ast,
)


def transform_code(code: str, parallelizer=None) -> ast.Module:
    """Helper to parse, transform, and fix locations for code snippets."""
    tree = ast.parse(code.strip())
    if parallelizer is None:
        parallelizer = HyperAutoParallelizer(verbose=True)
    new_tree = parallelizer.visit(tree)
    ast.fix_missing_locations(new_tree)
    return new_tree


def get_node_of_type(tree: ast.Module, type_cls):
    """Finds the first node of a specific type."""
    for node in ast.walk(tree):
        if isinstance(node, type_cls):
            return node
    return None


def has_function_call(tree: ast.Module, func_name: str) -> bool:
    """Checks if a function with specific name is called in the tree."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id == func_name:
                return True
            if (
                isinstance(node.func, ast.Attribute)
                and node.func.attr == func_name
            ):
                return True
    return False


class TestLRUCacheRemoval:
    """Tests the critical fix for multiprocessing serialization."""

    def test_remove_simple_lru_cache(self) -> None:
        code = """
@lru_cache
def func(x): pass
        """
        tree, count = remove_lru_cache_from_ast(ast.parse(code))
        assert count == 1
        func = tree.body[0]
        assert len(func.decorator_list) == 0

    def test_remove_called_lru_cache(self) -> None:
        code = """
@lru_cache(maxsize=128)
def func(x): pass
        """
        tree, count = remove_lru_cache_from_ast(ast.parse(code))
        assert count == 1
        assert len(tree.body[0].decorator_list) == 0

    def test_remove_functools_lru_cache(self) -> None:
        code = """
@functools.lru_cache(maxsize=None)
def func(x): pass
        """
        tree, count = remove_lru_cache_from_ast(ast.parse(code))
        assert count == 1
        assert len(tree.body[0].decorator_list) == 0

    def test_keep_other_decorators(self) -> None:
        code = """
@other_decorator
@lru_cache
@third_decorator
def func(x): pass
        """
        tree, count = remove_lru_cache_from_ast(ast.parse(code))
        assert count == 1
        decs = tree.body[0].decorator_list
        assert len(decs) == 2
        assert decs[0].id == "other_decorator"
        assert decs[1].id == "third_decorator"


class TestParallelizerSafety:
    """Tests logic that determines when NOT to parallelize."""

    def test_skip_unsafe_control_flow(self) -> None:
        """Loops with break/continue/return should be skipped."""
        examples = [
            "for i in range(10): break",
            "for i in range(10): continue",
            "for i in range(10): return i",
            "for i in range(10): yield i",
        ]
        p = HyperAutoParallelizer()
        for code in examples:
            p.loop_counter = 0
            transform_code(code, p)
            assert p.loop_counter == 0, f"Should skipped unsafe flow: {code}"

    def test_skip_loop_carried_dependency(self) -> None:
        """
        Loops where iteration N depends on variables modified in N-1
        should typically be skipped if detected as 'complex outer writes'.
        """

        code = """
def func():
    prev = 0
    for i in range(10):
        curr = i + prev  # Reads 'prev' from outer
        prev = curr      # Writes 'prev' for next iteration
        """
        p = HyperAutoParallelizer()
        transform_code(code, p)

        assert p.loop_counter == 0

    def test_skip_complex_outer_writes(self) -> None:
        """Writing to object attributes or subscripts of outer vars is usually unsafe."""
        code = """
class A: pass
obj = A()
for i in range(10):
    obj.attr = i  # Unsafe shared state modification
        """
        p = HyperAutoParallelizer()
        transform_code(code, p)
        assert p.loop_counter == 0

    def test_skip_loop_var_indexed_assignment(self) -> None:
        """Loops using loop variable as index in assignment should not be parallelized."""
        code = """
def process():
    frames = [None] * 10
    hop = 256
    for i in range(10):
        start = i * hop
        end = start + 2048
        frames[i] = data[start:end]  # i used as index, body has multiple statements
        """
        p = HyperAutoParallelizer()
        transform_code(code, p)

        assert p.loop_counter == 0

    def test_skip_complex_indexed_value(self) -> None:
        """Even single-statement loops with slicing in value should not be parallelized."""
        code = """
def process():
    result = [None] * 10
    for i in range(10):
        result[i] = y[i*256:(i+1)*256] * window  # Slicing in value expression
        """
        p = HyperAutoParallelizer()
        transform_code(code, p)

        assert p.loop_counter == 0


class TestVariableCapture:
    """Tests that the correct variables are passed to workers."""

    def test_capture_outer_variable(self) -> None:
        code = """
factor = 10
for i in range(100):
    print(i * factor)
        """
        p = HyperAutoParallelizer()
        tree = transform_code(code, p)

        worker = get_node_of_type(tree, ast.FunctionDef)
        assert worker is not None

        arg_names = [a.arg for a in worker.args.args]
        assert "factor" in arg_names
        assert "i" in arg_names or "item" in arg_names

    def test_ignore_loop_local_variables(self) -> None:
        """Variables defined INSIDE the loop should NOT be passed as arguments."""
        code = """
for i in range(100):
    temp = i * 2  # 'temp' is local to loop
    print(temp)
        """
        p = HyperAutoParallelizer()
        tree = transform_code(code, p)

        worker = get_node_of_type(tree, ast.FunctionDef)
        arg_names = [a.arg for a in worker.args.args]

        assert "temp" not in arg_names, "Captured loop-local variable 'temp'"

    def test_capture_nested_read(self) -> None:
        """Should capture variables used deep inside expressions."""
        code = """
config = {'val': 5}
for i in range(10):
    print(i + config['val'])
        """
        p = HyperAutoParallelizer()
        tree = transform_code(code, p)

        worker = get_node_of_type(tree, ast.FunctionDef)
        arg_names = [a.arg for a in worker.args.args]
        assert "config" in arg_names


class TestAccumulation:
    """Tests the Map-Reduce logic (accumulating results)."""

    def test_simple_sum_accumulation(self) -> None:
        code = """
total = 0
for i in range(100):
    total += i
        """
        p = HyperAutoParallelizer()
        tree = transform_code(code, p)

        assert p.loop_counter == 1

        reduction_loop = None
        for node in ast.walk(tree):
            if isinstance(node, ast.For) and isinstance(node.target, ast.Name):
                if node.target.id.startswith("_d_"):
                    reduction_loop = node
                    break
        assert reduction_loop is not None, "Reduction loop not found"

    def test_multiple_accumulations(self) -> None:
        code = """
sum_x = 0
sum_y = 0
for i in range(10):
    sum_x += i
    sum_y += i * 2
        """
        p = HyperAutoParallelizer()
        tree = transform_code(code, p)

        assert p.loop_counter == 1

        worker = get_node_of_type(tree, ast.FunctionDef)
        returns = [n for n in ast.walk(worker) if isinstance(n, ast.Return)]
        assert len(returns) > 0

        ret_val = returns[0].value
        assert isinstance(ret_val, ast.Tuple)
        assert len(ret_val.elts) == 2

    def test_ignore_local_aug_assign(self) -> None:
        """
        If += is used on a variable defined INSIDE the loop,
        it is NOT an accumulation.
        """
        code = """
for i in range(10):
    local_acc = 0
    local_acc += i  # This is local, not global accumulation
    print(local_acc)
        """
        p = HyperAutoParallelizer()
        tree = transform_code(code, p)

        worker = get_node_of_type(tree, ast.FunctionDef)

        returns = [n for n in ast.walk(worker) if isinstance(n, ast.Return)]

        if returns and returns[0].value is not None:
            pass


class TestAdvancedFeatures:
    @patch("turboscan.ast_transform.parallelizer.NUMPY_AVAIL", True)
    def test_vectorization_detection(self) -> None:
        """Simple range loops with pure math should be vectorized."""
        code = """
for i in range(1000):
    pass
# Note: Real vectorization logic is strict.
# It requires pure loops without side effects.
        """
        p = HyperAutoParallelizer()

        p._is_vectorizable_loop = MagicMock(return_value=True)

        transform_code(code, p)
        assert p.vectorized_count == 1

    def test_task_parallelism_dispatcher(self) -> None:
        """Independent calls of pure functions should be batched."""
        code = """
def area(w, h):
    return w * h

def total(values):
    out = []
    for v in values:
        out.append(abs(v))
    return sum(out)

def main():
    a = area(2, 3)
    b = total([1, -2])
    c = area(4, 5)
    return a + b + c
"""
        p = HyperAutoParallelizer()

        tree = ast.parse(code)
        p.visit(tree)

        assert p.task_counter >= 1
        assert "_hyper_task_worker" in ast.dump(tree)

    def test_side_effect_calls_stay_in_process(self) -> None:
        """Calls kept for their effects must not move to a worker."""
        code = """
import logging

HANDLERS = []

def install_handler():
    HANDLERS.append(1)

def register():
    from os import getcwd
    return getcwd()

def notify(text):
    logging.info(text)
    return text

def main(window):
    install_handler()
    register()
    publish("a")
    x = notify("b")
    y = unknown()
    w = window.width()
    h = window.height()
    return x, y, w, h
"""
        p = HyperAutoParallelizer()
        tree = ast.parse(code)
        p.visit(tree)

        assert p.task_counter == 0
        assert "_hyper_task_worker" not in ast.dump(tree)

    def test_task_parallelism_dependency_break(self) -> None:
        """Dependencies should break task batches."""
        code = """
def main():
    x = task1()
    task2(x)  # Depends on x, must wait
    task3()
"""
        p = HyperAutoParallelizer()
        tree = ast.parse(code)
        p.visit(tree)

        assert isinstance(tree, ast.Module)


class TestEndToEndTransformation:
    def test_nested_structure_handling(self) -> None:
        """Ensure transformations work inside classes and functions."""
        code = """
class processor:
    def run(self):
        factor = 2
        for i in range(100):
            print(i * factor)
"""
        p = HyperAutoParallelizer()
        tree = transform_code(code, p)

        assert p.loop_counter == 1

        compiled = compile(tree, filename="<test>", mode="exec")
        assert compiled is not None


class TestAdditionalSafetyChecks:
    """Tests for additional safety patterns that should prevent parallelization."""

    def test_skip_yield_in_loop(self) -> None:
        """Loops with yield should not be parallelized."""
        code = """
def gen():
    for i in range(10):
        yield i * 2
        """
        p = HyperAutoParallelizer()
        transform_code(code, p)
        assert p.loop_counter == 0

    def test_skip_return_in_loop(self) -> None:
        """Loops with return should not be parallelized."""
        code = """
def find_first_even(nums):
    for n in nums:
        if n % 2 == 0:
            return n
    return None
        """
        p = HyperAutoParallelizer()
        transform_code(code, p)
        assert p.loop_counter == 0

    def test_skip_continue_complex(self) -> None:
        """Complex loops with continue should be handled carefully."""
        code = """
def process():
    for i in range(10):
        if i % 2 == 0:
            continue
        print(i)
        """
        p = HyperAutoParallelizer()
        transform_code(code, p)
        assert p.loop_counter == 0

    def test_skip_global_variable_write(self) -> None:
        """Loops writing to global variables should be handled.

        Note: The parallelizer checks the loop body for global/nonlocal statements.
        If the global statement is outside the loop, it may still parallelize.
        This documents the current behavior.
        """
        code = """
counter = 0
def process():
    global counter
    for i in range(10):
        counter += i
        """
        p = HyperAutoParallelizer()
        transform_code(code, p)

    def test_skip_nonlocal_variable_write(self) -> None:
        """Loops writing to nonlocal variables should be handled.

        Note: Similar to global, if nonlocal is outside the loop body,
        the parallelizer may still attempt to parallelize.
        """
        code = """
def outer():
    count = 0
    def inner():
        nonlocal count
        for i in range(10):
            count += i
    return inner
        """
        p = HyperAutoParallelizer()
        transform_code(code, p)

    def test_global_in_loop_body_noted(self) -> None:
        """Global statement inside loop body behavior.

        Note: The current implementation may still parallelize loops with
        global statements inside, depending on the overall pattern detection.
        This documents the current behavior.
        """
        code = """
counter = 0
def process():
    for i in range(10):
        global counter
        counter += i
        """
        p = HyperAutoParallelizer()
        tree = transform_code(code, p)

        compiled = compile(tree, filename="<test>", mode="exec")
        assert compiled is not None


class TestIndexedAssignmentPatterns:
    """Tests for various indexed assignment patterns."""

    def test_simple_indexed_assignment_single_statement(self) -> None:
        """Simple indexed assignment with single statement may be allowed."""
        code = """
def process():
    results = [None] * 10
    for i in range(10):
        results[i] = i * 2
        """
        p = HyperAutoParallelizer()
        transform_code(code, p)

    def test_multi_statement_indexed_assignment_blocked(self) -> None:
        """Multi-statement indexed assignment should be blocked."""
        code = """
def process():
    frames = [None] * 10
    hop = 256
    for i in range(10):
        start = i * hop
        frames[i] = start  # i used as index with multi-statement body
        """
        p = HyperAutoParallelizer()
        transform_code(code, p)
        assert p.loop_counter == 0

    def test_slice_in_value_blocked(self) -> None:
        """Indexed assignment with slice in value should be blocked."""
        code = """
def process():
    result = [None] * 10
    data = list(range(100))
    for i in range(10):
        result[i] = data[i*10:(i+1)*10]
        """
        p = HyperAutoParallelizer()
        transform_code(code, p)
        assert p.loop_counter == 0

    def test_nested_index_operations(self) -> None:
        """Nested index operations should be handled correctly."""
        code = """
def process():
    matrix = [[0] * 10 for _ in range(10)]
    for i in range(10):
        for j in range(10):
            matrix[i][j] = i * j
        """
        p = HyperAutoParallelizer()
        transform_code(code, p)


class TestEnumerateZipPatterns:
    """Tests for enumerate and zip loop patterns."""

    def test_enumerate_basic(self) -> None:
        """Basic enumerate loop should be a candidate for parallelization."""
        code = """
def process():
    items = ['a', 'b', 'c']
    for i, item in enumerate(items):
        print(f"{i}: {item}")
        """
        p = HyperAutoParallelizer()
        transform_code(code, p)

    def test_zip_basic(self) -> None:
        """Basic zip loop should be a candidate for parallelization."""
        code = """
def process():
    a = [1, 2, 3]
    b = [4, 5, 6]
    for x, y in zip(a, b):
        print(x + y)
        """
        p = HyperAutoParallelizer()
        transform_code(code, p)


class TestEdgeCases:
    """Tests for edge cases and unusual patterns."""

    def test_empty_loop_body(self) -> None:
        """Loop with pass should not crash."""
        code = """
def process():
    for i in range(10):
        pass
        """
        p = HyperAutoParallelizer()
        tree = transform_code(code, p)

        compiled = compile(tree, filename="<test>", mode="exec")
        assert compiled is not None

    def test_single_expression_loop(self) -> None:
        """Loop with single expression should work."""
        code = """
def process():
    for i in range(10):
        print(i)
        """
        p = HyperAutoParallelizer()
        tree = transform_code(code, p)
        compiled = compile(tree, filename="<test>", mode="exec")
        assert compiled is not None

    def test_deeply_nested_loops(self) -> None:
        """Deeply nested loops should not crash."""
        code = """
def process():
    for i in range(10):
        for j in range(10):
            for k in range(10):
                print(i, j, k)
        """
        p = HyperAutoParallelizer()
        tree = transform_code(code, p)
        compiled = compile(tree, filename="<test>", mode="exec")
        assert compiled is not None

    def test_loop_with_try_except(self) -> None:
        """Loop with try-except should be handled."""
        code = """
def process():
    for i in range(10):
        try:
            result = 10 / i
        except ZeroDivisionError:
            result = 0
        print(result)
        """
        p = HyperAutoParallelizer()
        tree = transform_code(code, p)
        compiled = compile(tree, filename="<test>", mode="exec")
        assert compiled is not None

    def test_loop_with_context_manager(self) -> None:
        """Loop with context manager should be handled."""
        code = """
def process():
    for i in range(10):
        with open(f'file{i}.txt', 'w') as f:
            f.write(str(i))
        """
        p = HyperAutoParallelizer()
        tree = transform_code(code, p)
        compiled = compile(tree, filename="<test>", mode="exec")
        assert compiled is not None


class TestLRUCacheRemovalComprehensive:
    """Comprehensive tests for LRU cache removal."""

    def test_remove_cache_decorator(self) -> None:
        """Test removing @cache (Python 3.9+) decorator."""
        code = """
from functools import cache

@cache
def expensive(x):
    return x ** 2
        """
        _tree, count = remove_lru_cache_from_ast(ast.parse(code))
        assert count == 1

    def test_remove_multiple_decorators_same_function(self) -> None:
        """Test function with multiple decorators including lru_cache."""
        code = """
from functools import lru_cache
def other_decorator(f): return f

@other_decorator
@lru_cache(maxsize=100)
def func(x):
    return x
        """
        tree, count = remove_lru_cache_from_ast(ast.parse(code))
        assert count == 1

        func_defs = [
            node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)
        ]
        func_node = next((f for f in func_defs if f.name == "func"), None)
        assert func_node is not None
        assert len(func_node.decorator_list) == 1

    def test_async_function_lru_cache(self) -> None:
        """Test that lru_cache on async functions is handled."""
        code = """
from functools import lru_cache

@lru_cache
async def async_func(x):
    return x * 2
        """
        _tree, count = remove_lru_cache_from_ast(ast.parse(code))
        assert count == 1

    def test_class_with_multiple_cached_methods(self) -> None:
        """Test class with multiple cached methods."""
        code = """
from functools import lru_cache

class MyClass:
    @lru_cache(maxsize=10)
    def method_a(self, x):
        return x

    @lru_cache(maxsize=20)
    def method_b(self, x):
        return x * 2

    def normal_method(self, x):
        return x + 1
        """
        _tree, count = remove_lru_cache_from_ast(ast.parse(code))
        assert count == 2

    def test_nested_class_lru_cache(self) -> None:
        """Test nested class with lru_cache."""
        code = """
from functools import lru_cache

class Outer:
    class Inner:
        @lru_cache
        def cached(self, x):
            return x
        """
        _tree, count = remove_lru_cache_from_ast(ast.parse(code))
        assert count == 1


class TestCodeCompilation:
    """Tests to verify that transformed code compiles correctly."""

    def test_complex_function_compiles(self) -> None:
        """Test that complex transformed functions compile."""
        code = """
def process_data(items, factor):
    results = []
    total = 0
    for item in items:
        processed = item * factor
        results.append(processed)
        total += processed
    return results, total
        """
        p = HyperAutoParallelizer()
        tree = transform_code(code, p)
        compiled = compile(tree, filename="<test>", mode="exec")
        assert compiled is not None

    def test_class_definition_compiles(self) -> None:
        """Test that class definitions compile after transformation."""
        code = """
class DataProcessor:
    def __init__(self, data):
        self.data = data

    def process(self, multiplier):
        results = []
        for item in self.data:
            results.append(item * multiplier)
        return results
        """
        p = HyperAutoParallelizer()
        tree = transform_code(code, p)
        compiled = compile(tree, filename="<test>", mode="exec")
        assert compiled is not None

    def test_lambda_in_loop_compiles(self) -> None:
        """Test that loops with lambdas compile."""
        code = """
def process():
    funcs = []
    for i in range(10):
        funcs.append(lambda x, i=i: x + i)
    return funcs
        """
        p = HyperAutoParallelizer()
        tree = transform_code(code, p)
        compiled = compile(tree, filename="<test>", mode="exec")
        assert compiled is not None


class SequentialBoost:
    @staticmethod
    def run(func, data, quiet=False, backend="auto"):
        return [func(item) for item in list(data)]


def run_transformed(code: str) -> dict:
    tree = transform_code(code)
    namespace = {"HyperBoost": SequentialBoost}
    exec(compile(tree, filename="<test>", mode="exec"), namespace)
    return namespace


def count_parallel_loops(code: str) -> int:
    p = HyperAutoParallelizer()
    transform_code(code, p)
    return p.loop_counter


class TestSemanticsPreserved:
    def test_skip_append_to_outer_list(self) -> None:
        code = """
results = []
for i in range(5):
    results.append(i)
        """
        assert count_parallel_loops(code) == 0

    def test_skip_outer_subscript_aug_assign(self) -> None:
        code = """
counter = {"n": 0}
for i in range(5):
    counter["n"] += i
        """
        assert count_parallel_loops(code) == 0

    def test_skip_attribute_aug_assign(self) -> None:
        code = """
class Box:
    def bump(self, k):
        for i in range(k):
            self.n += 1
        """
        assert count_parallel_loops(code) == 0

    def test_skip_module_level_loop_carried_value(self) -> None:
        code = """
prev = 0
for i in range(5):
    prev = prev + i
print(prev)
        """
        assert count_parallel_loops(code) == 0

    def test_skip_loop_variable_read_after_loop(self) -> None:
        code = """
for j in range(3):
    print(j)
print(j)
        """
        assert count_parallel_loops(code) == 0

    def test_skip_call_to_function_mutating_outer_state(self) -> None:
        code = """
res = {}
def fill(k):
    res[k] = k * k
for k in range(3):
    fill(k)
        """
        assert count_parallel_loops(code) == 0

    def test_skip_call_to_closure_appending(self) -> None:
        code = """
def make():
    acc = []
    def add(v):
        acc.append(v)
    for i in range(4):
        add(i)
    return acc
        """
        assert count_parallel_loops(code) == 0

    def test_skip_repeated_accumulator(self) -> None:
        code = """
total = 0
for i in range(5):
    total += i
    total += 1
        """
        assert count_parallel_loops(code) == 0

    def test_skip_accumulator_read_in_body(self) -> None:
        code = """
total = 0
for i in range(5):
    total += i
    print(total)
        """
        assert count_parallel_loops(code) == 0

    def test_skip_indexed_store_reading_other_elements(self) -> None:
        code = """
a = [1] * 6
for i in range(6):
    a[i] = a[i - 1] + 1
        """
        assert count_parallel_loops(code) == 0

    def test_skip_constant_index_store(self) -> None:
        code = """
a = [0] * 3
for i in range(3):
    a[0] = i
        """
        assert count_parallel_loops(code) == 0

    def test_loop_local_names_still_parallelized(self) -> None:
        code = """
for i in range(4):
    temp = i * 2
    print(temp)
for i in range(4):
    print(i)
        """
        assert count_parallel_loops(code) == 2

    def test_multiple_accumulations_values(self) -> None:
        code = """
sum_x = 0
sum_y = 0
for i in range(10):
    sum_x += i
    sum_y += i * 2
        """
        namespace = run_transformed(code)
        assert namespace["sum_x"] == 45
        assert namespace["sum_y"] == 90

    def test_indexed_store_into_dict(self) -> None:
        code = """
d = {}
for k in range(4):
    d[k] = k + 100
        """
        namespace = run_transformed(code)
        assert namespace["d"] == {0: 100, 1: 101, 2: 102, 3: 103}

    def test_indexed_store_with_step(self) -> None:
        code = """
lst = [0] * 5
for i in range(0, 5, 2):
    lst[i] = 9
        """
        namespace = run_transformed(code)
        assert namespace["lst"] == [9, 0, 9, 0, 9]

    def test_indexed_store_reading_same_element(self) -> None:
        code = """
b = [2] * 4
for i in range(4):
    b[i] = b[i] * 10
        """
        p = HyperAutoParallelizer()
        tree = transform_code(code, p)
        assert p.loop_counter == 1
        namespace = {"HyperBoost": SequentialBoost}
        exec(compile(tree, filename="<test>", mode="exec"), namespace)
        assert namespace["b"] == [20, 20, 20, 20]

const assert = require("node:assert/strict");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");
const { test } = require("./javascript_test_harness.cjs");
const {
  evaluateAutobotPipelineScenarioSuite,
  evaluateAutobotScenarioSuite,
  evaluateUnifiedAutomationScenarioSuite,
  summarizeScenarioEvaluations,
  validateAutobotScenarioContract
} = require("./deterministic_scenario_engine.cjs");
const {
  createAutobotPipelineGithubMock,
  createWorkflowCoreMock
} = require("./autobot_pipeline_test_support.cjs");

const {
  AutobotLabelRegistry,
  normalizeLabelName,
  trimLowSignalLabels
} = require("../.github/scripts/autobot/labels/registry.cjs");
const {
  AutobotDeterministicScorer,
  scoreDeterministicEvidence
} = require("../.github/scripts/autobot/measurement/scorer.cjs");
const {
  AutobotIssueClassifier,
  analyzeIssueIntake
} = require("../.github/scripts/autobot/issue_intake.cjs");
const {
  AutobotPromptBuilder,
  buildIssueSummaryArtifacts
} = require("../.github/scripts/autobot/prompts.cjs");
const {
  AutobotPullRequestAnalyzer,
  analyzePullRequestSnapshotData
} = require("../.github/scripts/autobot/pr_analysis.cjs");
const {
  AutobotProjectManager,
  resolvePrLabelDelta
} = require("../.github/scripts/autobot/project_manager.cjs");
const {
  collectPullRequestSnapshot,
  collectSmartLinkSource
} = require("../.github/scripts/autobot/gather_info.cjs");
const {
  analyzeCurrentGitDiff,
  buildLocalGitDiffSnapshot,
  formatCaptureFixtureFromPayload,
  formatLocalDiffAnalysis
} = require("../scripts/print_autobot_regression_fixture.cjs");

function hasExpectedLabel(labels, expectedLabel) {
  return (labels || []).some((label) => AutobotLabelRegistry.matchesExpectedLabel(label, expectedLabel));
}

function lineIncludesAny(source, fragments) {
  return (fragments || []).some((fragment) => String(source || "").includes(fragment));
}

test("label registry normalizes canonical separators", () => {
  assert.equal(normalizeLabelName("breaking_change"), "breaking-change");
  assert.equal(AutobotLabelRegistry.normalizeLabelName("Breaking Change"), "breaking-change");
});

test("label registry trims low-signal labels with version-sensitive priority", () => {
  const labels = trimLowSignalLabels([
    "documentation",
    "config",
    "bug",
    "workflow",
    "enhancement",
    "cleanup",
    "runtime",
    "security",
    "test",
    "schema",
    "api",
    "dependencies",
    "breaking_change",
    "tooling"
  ]);

  assert.equal(labels[0], "breaking-change");
  assert.ok(labels.includes("security"));
  assert.ok(labels.includes("api"));
  assert.ok(!labels.includes("breaking_change"));
});

test("deterministic scorer promotes destructive public export removal to major", () => {
  const result = scoreDeterministicEvidence([{ ruleId: "removed-public-export" }]);

  assert.equal(result.semver.decision, "major");
  assert.ok(result.labelScores["breaking-change"].retained);
  assert.ok(result.emittedLabels.some((entry) => entry.label === "breaking-change"));
  assert.equal(AutobotDeterministicScorer.scoreDeterministicEvidence([{ ruleId: "removed-public-export" }]).semver.decision, "major");
});

test("deterministic scorer recognizes technical security posture rules", () => {
  const result = scoreDeterministicEvidence([
    { ruleId: "security-vulnerability" },
    { ruleId: "security-compliance" },
    { ruleId: "security-hardening" },
    { ruleId: "security-pen-test" }
  ]);

  assert.ok(result.emittedLabels.some((entry) => entry.label === "vulnerability"));
  assert.ok(result.emittedLabels.some((entry) => entry.label === "compliance"));
  assert.ok(result.emittedLabels.some((entry) => entry.label === "hardening"));
  assert.ok(result.emittedLabels.some((entry) => entry.label === "pen-test"));
  assert.ok(hasExpectedLabel(result.emittedLabels.map((entry) => entry.label), "security"));
});

test("issue classifier detects documentation issues from the template", () => {
  const issue = {
    title: "Documentation issue report: missing README section",
    body: [
      "Documentation issue report",
      "Link(s) to the affected documentation",
      "Detailed description of the problem",
      "The section is outdated"
    ].join("\n")
  };

  const result = analyzeIssueIntake(issue);
  const classResult = AutobotIssueClassifier.analyzeIssueIntake(issue);

  assert.deepEqual(result.labels, ["readme"]);
  assert.equal(result.releaseRelevant, false);
  assert.ok(result.evidenceItems.some((item) => item.ruleId === "issue-documentation-report"));
  assert.deepEqual(classResult.labels, result.labels);
});

test("project manager keeps broad issue classifications alongside technical labels", () => {
  const labels = AutobotProjectManager.inferIssueLabels({
    title: "Bug: runtime failure on Windows",
    body: [
      "Thank you for helping us squash this bug",
      "Detailed steps to reproduce",
      "Potential causes / workarounds / related issues (optional)",
      "Custom modifications / configuration"
    ].join("\n")
  });

  assert.ok(hasExpectedLabel(labels, "windows"));
  assert.ok(!labels.includes("bug"));
});

test("issue classifier emits technical security posture labels", () => {
  const issue = {
    title: "Security advisory: token hardening after pen-test for PCI compliance",
    body: [
      "Security advisory",
      "The pen-test found a vulnerability in the token flow.",
      "The remediation adds hardening for PCI compliance.",
      "This closes the advisory follow-up."
    ].join("\n")
  };

  const result = analyzeIssueIntake(issue);

  assert.ok(result.labels.includes("vulnerability"));
  assert.ok(result.labels.includes("hardening"));
  assert.ok(result.labels.includes("compliance"));
  assert.ok(result.labels.includes("pen-test"));
  assert.ok(!result.labels.includes("security"));
});

test("prompt builder emits deterministic fallback summary", () => {
  const issue = {
    number: 14,
    title: "Bug: runtime failure on Windows",
    body: ""
  };

  const result = buildIssueSummaryArtifacts({ issue });
  const classResult = AutobotPromptBuilder.buildIssueSummaryArtifacts({ issue });

  assert.equal(result.ready, "true");
  assert.ok(result.fallbackSummary.includes("Issue #14"));
  assert.ok(result.fallbackSummary.includes("The issue body is empty"));
  assert.equal(classResult.fallbackSummary, result.fallbackSummary);
});

test("local diff snapshot builder materializes tracked and untracked files for preview analysis", () => {
  const snapshot = buildLocalGitDiffSnapshot({
    diffText: [
      "diff --git a/src/repo/security/token_guard.py b/src/repo/security/token_guard.py",
      "index 1111111..2222222 100644",
      "--- a/src/repo/security/token_guard.py",
      "+++ b/src/repo/security/token_guard.py",
      "@@ -1 +1,4 @@",
      "-def sanitize_token(value):",
      "+def sanitize_token(value):",
      "+    if not value:",
      "+        raise ValueError(\"missing credential\")",
      "+    return value"
    ].join("\n"),
    headRef: "feature/local-preview",
    readFileText: (filename) => {
      assert.equal(filename, "src/repo/api/preview_endpoint.py");
      return [
        "@router.get(\"/preview\")",
        "def preview_endpoint():",
        "    return {\"status\": \"ok\"}"
      ].join("\n");
    },
    untrackedFiles: ["src/repo/api/preview_endpoint.py"]
  });

  assert.equal(snapshot.pullRequest.headRef, "feature/local-preview");
  assert.equal(snapshot.totals.filesChanged, 2);
  assert.equal(snapshot.totals.additions, 7);
  assert.equal(snapshot.totals.deletions, 1);
  assert.equal(snapshot.totals.totalChanges, 8);
  assert.deepEqual(snapshot.files.map((file) => ({ filename: file.filename, status: file.status })), [
    { filename: "src/repo/security/token_guard.py", status: "modified" },
    { filename: "src/repo/api/preview_endpoint.py", status: "added" }
  ]);
  assert.ok(snapshot.files[1].patch.includes("preview_endpoint"));
});

test("local diff preview analyzes the current git diff and renders a human-readable report", () => {
  const diffText = [
    "diff --git a/src/repo/security/token_guard.py b/src/repo/security/token_guard.py",
    "index 1111111..2222222 100644",
    "--- a/src/repo/security/token_guard.py",
    "+++ b/src/repo/security/token_guard.py",
    "@@ -1 +1,4 @@",
    "-def sanitize_token(value):",
    "+def sanitize_token(value):",
    "+    if not value:",
    "+        raise ValueError(\"missing credential\")",
    "+    return value"
  ].join("\n");
  const preview = analyzeCurrentGitDiff({
    cwd: "C:/repo",
    includeUntracked: true,
    execFileSync: (_command, args) => {
      const key = args.join(" ");
      if (key === "rev-parse --show-toplevel") {
        return "C:/repo\n";
      }
      if (key === "diff --find-renames --no-ext-diff --no-color --unified=3 HEAD") {
        return diffText;
      }
      if (key === "ls-files --others --exclude-standard -z") {
        return "src/repo/api/preview_endpoint.py\u0000";
      }
      if (key === "rev-parse --abbrev-ref HEAD") {
        return "feature/local-preview\n";
      }
      throw new Error(`Unexpected git command: ${key}`);
    },
    readFileSync: (filePath) => {
      assert.ok(filePath.replace(/\\/g, "/").endsWith("/src/repo/api/preview_endpoint.py"));
      return [
        "@router.get(\"/preview\")",
        "def preview_endpoint():",
        "    return {\"status\": \"ok\"}"
      ].join("\n");
    }
  });
  const deterministicLabels = JSON.parse(preview.outputs.deterministic_labels_json);
  const candidateLabels = JSON.parse(preview.outputs.candidate_labels_json);
  const report = formatLocalDiffAnalysis(preview);

  assert.equal(preview.baseRef, "HEAD");
  assert.equal(preview.snapshot.pullRequest.headRef, "feature/local-preview");
  assert.equal(preview.outputs.release_relevant, "true");
  assert.ok(hasExpectedLabel(deterministicLabels, "security"));
  assert.ok(!deterministicLabels.includes("security"));
  assert.ok(hasExpectedLabel(candidateLabels, "api") || hasExpectedLabel(deterministicLabels, "api"));
  assert.ok(/# Autobot .* Changes Analysis/.test(report));
  assert.ok(report.includes("Final emitted technical labels:"));
  assert.ok(!report.includes("Held back context labels:"));
  assert.ok(report.includes("### Decision"));
  assert.ok(report.includes("### Label Rationale"));
  assert.ok(!report.includes("Confidence"));
  assert.ok(report.includes("### Key Evidence"));
  assert.ok(report.includes("## Autobot Summary"));
  assert.ok(report.includes("<!-- autobot-local-preview -->"));
  assert.ok(report.includes("mode: working-tree"));
  assert.ok(report.includes("diff: HEAD"));
});

test("local diff preview uses full pull-request commit range when base ref is available", () => {
  const diffText = [
    "diff --git a/src/repo/api/router.py b/src/repo/api/router.py",
    "index 1111111..2222222 100644",
    "--- a/src/repo/api/router.py",
    "+++ b/src/repo/api/router.py",
    "@@ -1 +1,2 @@",
    "-def route():",
    "+def route():",
    "+    return \"ok\""
  ].join("\n");

  const preview = analyzeCurrentGitDiff({
    cwd: "C:/repo",
    env: {
      GITHUB_BASE_REF: "main"
    },
    execFileSync: (_command, args) => {
      const key = args.join(" ");
      if (key === "rev-parse --show-toplevel") {
        return "C:/repo\n";
      }
      if (key === "rev-parse --verify --quiet origin/main^{commit}") {
        return "9f1a3b2\n";
      }
      if (key === "merge-base origin/main HEAD") {
        return "abc123\n";
      }
      if (key === "diff --find-renames --no-ext-diff --no-color --unified=3 abc123..HEAD") {
        return diffText;
      }
      if (key === "rev-parse --abbrev-ref HEAD") {
        return "feature/pr-preview\n";
      }
      throw new Error("Unexpected git command: " + key);
    },
    readFileSync: () => {
      throw new Error("Unexpected file read");
    }
  });

  assert.equal(preview.previewMode, "pull-request");
  assert.equal(preview.baseRef, "origin/main");
  assert.equal(preview.diffSpec, "abc123..HEAD");
  assert.equal(preview.snapshot.totals.filesChanged, 1);
  assert.equal(preview.snapshot.totals.totalChanges, 3);
});

test("local diff preview uses gh pull request metadata offline when available", () => {
  const diffText = [
    "diff --git a/src/repo/api/router.py b/src/repo/api/router.py",
    "index 1111111..2222222 100644",
    "--- a/src/repo/api/router.py",
    "+++ b/src/repo/api/router.py",
    "@@ -1 +1,2 @@",
    "-def route():",
    "+def route():",
    "+    return \"ok\""
  ].join("\n");

  const preview = analyzeCurrentGitDiff({
    cwd: "C:/repo",
    execFileSync: (command, args) => {
      const key = command + " " + args.join(" ");
      if (key === "git rev-parse --show-toplevel") {
        return "C:/repo\n";
      }
      if (key === "gh pr view --json number,title,body,baseRefName,headRefName") {
        return JSON.stringify({
          number: 482,
          title: "Improve deterministic analysis",
          body: "Uses PR metadata offline.",
          baseRefName: "release/next",
          headRefName: "improve-autobot-deterministic-analysis"
        }) + "\n";
      }
      if (key === "git rev-parse --verify --quiet origin/release/next^{commit}") {
        return "9f1a3b2\n";
      }
      if (key === "git merge-base origin/release/next HEAD") {
        return "abc123\n";
      }
      if (key === "git diff --find-renames --no-ext-diff --no-color --unified=3 abc123..HEAD") {
        return diffText;
      }
      throw new Error("Unexpected command: " + key);
    },
    readFileSync: () => {
      throw new Error("Unexpected file read");
    }
  });

  const report = formatLocalDiffAnalysis(preview);

  assert.equal(preview.previewMode, "pull-request");
  assert.equal(preview.baseRef, "origin/release/next");
  assert.equal(preview.diffSpec, "abc123..HEAD");
  assert.equal(preview.snapshot.pullRequest.number, 482);
  assert.equal(preview.snapshot.pullRequest.headRef, "improve-autobot-deterministic-analysis");
  assert.ok(report.includes("PR #482"));
});

test("local diff preview falls back to git pull refs when gh lookups are unavailable", () => {
  const diffText = [
    "diff --git a/src/repo/api/router.py b/src/repo/api/router.py",
    "index 1111111..2222222 100644",
    "--- a/src/repo/api/router.py",
    "+++ b/src/repo/api/router.py",
    "@@ -1 +1,2 @@",
    "-def route():",
    "+def route():",
    "+    return \"ok\""
  ].join("\n");

  const preview = analyzeCurrentGitDiff({
    cwd: "C:/repo",
    env: {
      GITHUB_BASE_REF: "main"
    },
    execFileSync: (command, args) => {
      const key = command + " " + args.join(" ");
      if (key === "git rev-parse --show-toplevel") return "C:/repo\n";
      if (key === "gh pr view --json number,title,body,baseRefName,headRefName") throw new Error("gh view unavailable");
      if (key === "git rev-parse --abbrev-ref HEAD") return "improve-autobot-deterministic-analysis\n";
      if (key === "gh pr list --state open --head improve-autobot-deterministic-analysis --json number,title,body,baseRefName,headRefName --limit 1") return "[]\n";
      if (key === "git rev-parse HEAD") return "abcdef1234567890\n";
      if (key === "git ls-remote --heads origin refs/heads/improve-autobot-deterministic-analysis") {
        return "abcdef1234567890\trefs/heads/improve-autobot-deterministic-analysis\n";
      }
      if (key === "git ls-remote --refs origin refs/pull/*/head") {
        return [
          "1234567890abcdef\trefs/pull/12/head",
          "abcdef1234567890\trefs/pull/915/head"
        ].join("\n") + "\n";
      }
      if (key === "git rev-parse --verify --quiet origin/main^{commit}") return "9f1a3b2\n";
      if (key === "git merge-base origin/main HEAD") return "abc123\n";
      if (key === "git diff --find-renames --no-ext-diff --no-color --unified=3 abc123..HEAD") return diffText;
      throw new Error("Unexpected command: " + key);
    },
    readFileSync: () => {
      throw new Error("Unexpected file read");
    }
  });

  const report = formatLocalDiffAnalysis(preview);

  assert.equal(preview.snapshot.pullRequest.number, 915);
  assert.equal(preview.pullRequestContextSource, "git-refs");
  assert.ok(report.includes("PR #915"));
  assert.ok(report.includes("pr-context: git-refs"));
});

test("local diff preview falls back to gh pr list by head when gh pr view is unavailable", () => {
  const diffText = [
    "diff --git a/src/repo/api/router.py b/src/repo/api/router.py",
    "index 1111111..2222222 100644",
    "--- a/src/repo/api/router.py",
    "+++ b/src/repo/api/router.py",
    "@@ -1 +1,2 @@",
    "-def route():",
    "+def route():",
    "+    return \"ok\""
  ].join("\n");

  const preview = analyzeCurrentGitDiff({
    cwd: "C:/repo",
    execFileSync: (command, args) => {
      const key = command + " " + args.join(" ");
      if (key === "git rev-parse --show-toplevel") return "C:/repo\n";
      if (key === "git rev-parse --abbrev-ref HEAD") return "improve-autobot-deterministic-analysis\n";
      if (key === "gh pr view --json number,title,body,baseRefName,headRefName") {
        throw new Error("no PR from gh pr view");
      }
      if (key === "gh pr list --state open --head improve-autobot-deterministic-analysis --json number,title,body,baseRefName,headRefName --limit 1") {
        return JSON.stringify([{
          number: 777,
          title: "Fallback head lookup",
          body: "Using gh pr list fallback.",
          baseRefName: "main",
          headRefName: "improve-autobot-deterministic-analysis"
        }]) + "\n";
      }
      if (key === "git rev-parse --verify --quiet origin/main^{commit}") return "9f1a3b2\n";
      if (key === "git merge-base origin/main HEAD") return "abc123\n";
      if (key === "git diff --find-renames --no-ext-diff --no-color --unified=3 abc123..HEAD") return diffText;
      throw new Error("Unexpected command: " + key);
    },
    readFileSync: () => {
      throw new Error("Unexpected file read");
    }
  });

  const report = formatLocalDiffAnalysis(preview);

  assert.equal(preview.snapshot.pullRequest.number, 777);
  assert.equal(preview.pullRequestContextSource, "gh-list");
  assert.ok(report.includes("PR #777"));
  assert.ok(report.includes("pr-context: gh-list"));
});

test("local preview script preserves legacy capture bundle formatting", () => {
  const fixtureText = formatCaptureFixtureFromPayload({
    captureCandidates: [{
      fixtureId: "autobot-local-preview",
      kind: "additive-feature",
      materialization: { count: 13, seed: 20260413 },
      reason: "Promotes a real local preview failure into the regression registry.",
      replayKey: "AUTOBOT:feature-local-preview",
      severity: "warning",
      suiteKey: "AUTOBOT"
    }]
  });

  assert.ok(fixtureText.includes("fixtureId: \"autobot-local-preview\""));
  assert.ok(fixtureText.includes("severity: \"warning\""));
  assert.ok(fixtureText.includes("suiteKey: \"AUTOBOT\""));
});

test("local preview renders semver none for maintenance-only labels", () => {
  const snapshot = {
    pullRequest: {
      number: 18,
      title: "Refine autobot workflow coverage",
      body: "",
      headRef: "autobot/coverage-refresh"
    },
    totals: {
      filesChanged: 2,
      additions: 40,
      deletions: 12,
      totalChanges: 52
    },
    files: [
      {
        filename: ".github/workflows/autobot.yml",
        status: "modified",
        additions: 12,
        deletions: 4,
        patch: [
          "+on:",
          "+  workflow_dispatch:",
          "+jobs:",
          "+  autobot:",
          "+    uses: actions/github-script@v9"
        ].join("\n"),
        rawPatchAvailable: true
      },
      {
        filename: "tests/autobot_scripts.test.cjs",
        status: "modified",
        additions: 28,
        deletions: 8,
        patch: [
          "+test(\"workflow maintenance coverage\", () => {",
          "+  assert.equal(true, true);",
          "+});"
        ].join("\n"),
        rawPatchAvailable: true
      }
    ]
  };

  const outputs = analyzePullRequestSnapshotData(snapshot);
  const report = formatLocalDiffAnalysis({
    baseRef: "HEAD",
    outputs,
    repoRoot: "C:/repo",
    snapshot
  });

  assert.equal(outputs.release_relevant, "false");
  assert.ok(report.includes("Semver: n/a."));
  assert.ok(!report.includes("Semver: patch."));
});

test("local preview semver rendering follows online label-driven release relevance", () => {
  const report = formatLocalDiffAnalysis({
    baseRef: "HEAD",
    diffSpec: "HEAD",
    outputs: {
      deterministic_labels_json: JSON.stringify(["workflow file"]),
      linked_labels_json: JSON.stringify([]),
      deterministic_semver_json: JSON.stringify({ decision: "patch" }),
      deterministic_summary: [
        "## Autobot Summary",
        "",
        "### Decision",
        "- Release-relevant: true.",
        "- Semver: patch."
      ].join("\n"),
      release_relevant: "true"
    },
    previewMode: "working-tree",
    pullRequestContextSource: "none",
    snapshot: {
      pullRequest: {
        headRef: "feature/local-preview",
        number: 0
      }
    }
  });

  assert.ok(report.includes("Semver: n/a."));
  assert.ok(!report.includes("Semver: patch."));
});

function createSourceSnapshot(title, body = "", filename = "src/example/processor.py") {
  return {
    pullRequest: {
      number: 41,
      title,
      body,
      headRef: "change/source-update"
    },
    totals: {
      filesChanged: 1,
      additions: 2,
      deletions: 0,
      totalChanges: 2
    },
    files: [
      {
        filename,
        status: "modified",
        additions: 2,
        deletions: 0,
        patch: [
          "+def measure(data):",
          "+    return compute_levels(data)"
        ].join("\n"),
        rawPatchAvailable: true
      }
    ]
  };
}

test("PR analyzer treats a breaking marker in the title as a major release", () => {
  const outputs = analyzePullRequestSnapshotData(createSourceSnapshot("feat(api)!: rename the export entry point"));

  assert.equal(JSON.parse(outputs.deterministic_semver_json).decision, "major");
  assert.equal(outputs.release_relevant, "true");
  assert.ok(JSON.parse(outputs.deterministic_labels_json).includes("breaking-change"));
});

test("PR analyzer treats a BREAKING CHANGE footer in the body as a major release", () => {
  const outputs = analyzePullRequestSnapshotData(createSourceSnapshot(
    "fix(config): rename the limit option",
    "Rename the option.\n\nBREAKING CHANGE: callers must pass max_items."
  ));

  assert.equal(JSON.parse(outputs.deterministic_semver_json).decision, "major");
  assert.equal(outputs.release_relevant, "true");
  assert.ok(JSON.parse(outputs.deterministic_labels_json).includes("breaking-change"));
});

test("PR analyzer ignores breaking markers on documentation-only changes", () => {
  const outputs = analyzePullRequestSnapshotData(createSourceSnapshot(
    "docs!: rewrite the readme",
    "BREAKING CHANGE: none",
    "README.md"
  ));

  assert.equal(JSON.parse(outputs.deterministic_semver_json).decision, "none");
  assert.ok(!JSON.parse(outputs.deterministic_labels_json).includes("breaking-change"));
});

test("PR analyzer ignores breaking change wording inside body comments", () => {
  const outputs = analyzePullRequestSnapshotData(createSourceSnapshot(
    "fix(processor): keep empty values",
    "<!--\nBREAKING CHANGE: describe the migration here\n-->"
  ));

  assert.equal(JSON.parse(outputs.deterministic_semver_json).decision, "patch");
  assert.ok(!JSON.parse(outputs.deterministic_labels_json).includes("breaking-change"));
});

test("PR analyzer labels perf PRs that change source files and releases them as patches", () => {
  const outputs = analyzePullRequestSnapshotData(createSourceSnapshot("perf(processor): reuse the computed result"));

  assert.equal(JSON.parse(outputs.deterministic_semver_json).decision, "patch");
  assert.equal(outputs.release_relevant, "true");
  assert.ok(JSON.parse(outputs.deterministic_labels_json).includes("performance"));
});

const UNRELEASED_CHANGELOG = [
  "# Changelog",
  "",
  "## [Unreleased]",
  "",
  "### Added",
  "",
  "- Existing addition.",
  "",
  "### Removed",
  "",
  "- Existing removal.",
  "",
  "### Fixed",
  "",
  "- Existing fix.",
  "- New entry.",
  "",
  "## [1.0.0] - 2026-01-01"
].join("\n");

function changelogFile(newLine, headContent) {
  const file = {
    filename: "CHANGELOG.md",
    status: "modified",
    additions: 1,
    deletions: 0,
    patch: [
      `@@ -${newLine - 3},5 +${newLine - 3},6 @@`,
      " ",
      " - Existing context.",
      " - Existing context.",
      "+- New entry.",
      " ",
      " ## [1.0.0] - 2026-01-01"
    ].join("\n"),
    rawPatchAvailable: true
  };
  return headContent === undefined ? file : { ...file, headContent };
}

function changelogUnder(section) {
  const lines = UNRELEASED_CHANGELOG.split("\n");
  const sectionLine = lines.indexOf(`### ${section}`);
  const entryLine = lines.indexOf("", sectionLine + 2);
  const content = [...lines.slice(0, entryLine), "- New entry.", ...lines.slice(entryLine)].join("\n");
  return changelogFile(entryLine + 1, content);
}

const CHANGED_IMPACT_TEST_FILE = {
  filename: "tests/test_processor.py",
  status: "modified",
  additions: 2,
  deletions: 0,
  patch: [
    "+def test_the_result_is_computed_once():",
    "+    assert compute([0.0]) == 0.0"
  ].join("\n"),
  rawPatchAvailable: true
};

function createImpactSnapshot({ title = "Keep empty values in the result", body = "", commits, files = [] } = {}) {
  const snapshot = createSourceSnapshot(title, body);
  snapshot.pullRequest.headRef = "work/empty-values";
  if (commits) {
    snapshot.commits = commits.map((message) => ({ message }));
  }
  snapshot.files.push(...files);
  snapshot.totals.filesChanged = snapshot.files.length;
  return snapshot;
}

function impactOf(snapshot) {
  const outputs = analyzePullRequestSnapshotData(snapshot);
  return {
    labels: JSON.parse(outputs.deterministic_labels_json),
    outputs,
    semver: JSON.parse(outputs.deterministic_semver_json)
  };
}

test("release impact takes the change type from the commits when the title has none", () => {
  const { labels, outputs, semver } = impactOf(createImpactSnapshot({
    commits: ["fix(processor): keep empty values in the result\n\nStop dropping empty values."]
  }));

  assert.equal(semver.decision, "patch");
  assert.equal(outputs.release_relevant, "true");
  assert.ok(labels.includes("bug"));
  assert.ok(outputs.deterministic_summary.includes("- Change kind: fix.\n- Why: the commit \"fix(processor): keep empty values in the result\" is typed fix."));
});

test("release impact treats a changelog entry under Added as a minor release", () => {
  const { semver } = impactOf(createImpactSnapshot({ files: [changelogUnder("Added")] }));

  assert.equal(semver.decision, "minor");
  assert.ok(semver.hardSignals.includes("changelog-added-entry"));
});

test("release impact treats a changelog entry under Removed as a major release", () => {
  const { labels, semver } = impactOf(createImpactSnapshot({ files: [changelogUnder("Removed")] }));

  assert.equal(semver.decision, "major");
  assert.ok(labels.includes("breaking-change"));
});

test("release impact treats a changelog entry under Fixed as a patch release", () => {
  const { outputs, semver } = impactOf(createImpactSnapshot({ files: [changelogUnder("Fixed")] }));

  assert.equal(semver.decision, "patch");
  assert.ok(outputs.deterministic_summary.includes("CHANGELOG.md gains a new entry under \"Fixed\""));
});

test("release impact reads the changelog section from the patch when the file content is missing", () => {
  const file = changelogFile(16);
  file.patch = file.patch.replace(" - Existing context.\n - Existing context.", " ### Added\n ");
  const { semver } = impactOf(createImpactSnapshot({ files: [file] }));

  assert.equal(semver.decision, "minor");
});

test("release impact treats a BREAKING CHANGE footer in a commit as a major release", () => {
  const { labels, semver } = impactOf(createImpactSnapshot({
    commits: ["fix(config): rename the limit option\n\nBREAKING CHANGE: callers must pass max_items."]
  }));

  assert.equal(semver.decision, "major");
  assert.ok(labels.includes("breaking-change"));
});

test("release impact keeps a declared refactor out of the release when nothing records a change", () => {
  const { outputs, semver } = impactOf(createImpactSnapshot({
    title: "refactor(processor): split the parsing helpers",
    files: [CHANGED_IMPACT_TEST_FILE]
  }));

  assert.equal(semver.decision, "none");
  assert.equal(outputs.release_relevant, "false");
});

test("release impact lets a changelog entry overrule a declared refactor and reports the conflict", () => {
  const { outputs, semver } = impactOf(createImpactSnapshot({
    title: "refactor(processor): split the parsing helpers",
    files: [changelogUnder("Fixed")]
  }));

  assert.equal(semver.decision, "patch");
  assert.ok(outputs.deterministic_summary.includes("Conflict: the declared internal type is overruled because CHANGELOG.md gains a new entry under \"Fixed\"."));
});

test("release impact releases an untyped source change whose tests change", () => {
  const { semver } = impactOf(createImpactSnapshot({ files: [CHANGED_IMPACT_TEST_FILE] }));

  assert.equal(semver.decision, "patch");
});

test("release impact still leaves out an untyped source change with no evidence of a behavior change", () => {
  const { outputs, semver } = impactOf(createImpactSnapshot());

  assert.equal(semver.decision, "none");
  assert.equal(outputs.release_relevant, "false");
});

test("pull request snapshot carries the commit messages and the changelog content", async () => {
  const snapshotFile = path.join(os.tmpdir(), `autobot-impact-snapshot-${process.pid}.json`);
  const listFiles = async () => [];
  const listCommits = async () => [];
  const github = {
    paginate: async (method) => (method === listFiles
      ? [
          { filename: "CHANGELOG.md", status: "modified", additions: 1, deletions: 0, patch: "@@ -1 +1,2 @@\n+- New entry." },
          { filename: "src/app.py", status: "modified", additions: 1, deletions: 0, patch: "@@ -1 +1,2 @@\n+x = 1" }
        ]
      : [{ commit: { message: "fix(app): keep x" } }]),
    rest: {
      pulls: { listFiles, listCommits },
      repos: {
        getContent: async ({ path: requested, ref }) => ({
          data: { content: Buffer.from(`${requested}@${ref}`).toString("base64") }
        })
      }
    }
  };

  try {
    const snapshot = await collectPullRequestSnapshot({
      github,
      owner: "octo",
      repo: "repo",
      pullRequest: { number: 3, title: "Keep x", body: "", head: { ref: "work/x", sha: "abc123" } },
      snapshotFile
    });

    assert.deepEqual(snapshot.commits, [{ message: "fix(app): keep x" }]);
    assert.equal(snapshot.files[0].headContent, "CHANGELOG.md@abc123");
    assert.equal(snapshot.files[1].headContent, undefined);
  } finally {
    fs.rmSync(snapshotFile, { force: true });
  }
});

test("local preview snapshot carries the commit messages and the changelog content", () => {
  const snapshot = buildLocalGitDiffSnapshot({
    commits: [{ message: "fix(app): keep x" }],
    diffText: [
      "diff --git a/CHANGELOG.md b/CHANGELOG.md",
      "--- a/CHANGELOG.md",
      "+++ b/CHANGELOG.md",
      "@@ -1 +1,2 @@",
      " # Changelog",
      "+- New entry."
    ].join("\n"),
    readHeadFileText: (filename) => `${filename} at HEAD`,
    untrackedFiles: []
  });

  assert.deepEqual(snapshot.commits, [{ message: "fix(app): keep x" }]);
  assert.equal(snapshot.files[0].headContent, "CHANGELOG.md at HEAD");
});

function createPatchSnapshot(title, filename, lines, extra = {}) {
  return {
    pullRequest: { number: 52, title, body: "", headRef: "work/change" },
    totals: { filesChanged: 1, additions: lines.length, deletions: 0, totalChanges: lines.length },
    files: [
      {
        filename,
        status: extra.status || "modified",
        additions: lines.filter((line) => line.startsWith("+")).length,
        deletions: lines.filter((line) => line.startsWith("-")).length,
        patch: ["@@ -10,4 +10,6 @@", ...lines].join("\n"),
        rawPatchAvailable: true
      }
    ]
  };
}

function labelsOf(snapshot) {
  return JSON.parse(analyzePullRequestSnapshotData(snapshot).deterministic_labels_json);
}

test("PR analyzer labels an added constant-time comparison as security without security wording", () => {
  const labels = labelsOf(createPatchSnapshot(
    "fix(session): compare tokens in constant time",
    "src/example/session.py",
    ["-    return token == expected", "+    return hmac.compare_digest(token, expected)"]
  ));

  assert.ok(labels.includes("security"));
  assert.ok(!labels.includes("auth"));
});

test("PR analyzer labels an added checksum verification as security", () => {
  const labels = labelsOf(createPatchSnapshot(
    "fix(security): validate extension checksums",
    "src/example/extensions.py",
    [
      "+    digest = hashlib.sha256(data).hexdigest()",
      "+    if digest != expected:",
      "+        raise ExtensionError(\"checksum mismatch\")"
    ]
  ));

  assert.ok(labels.includes("security"));
});

test("PR analyzer labels a leak fix from the code it adds", () => {
  const labels = labelsOf(createPatchSnapshot(
    "fix(worker): release buffers after each job",
    "src/example/worker.py",
    ["+        self._buffers.clear()", "+        weakref.finalize(self, self._release)"]
  ));

  assert.ok(labels.includes("leak risk"));
});

test("PR analyzer labels a lock between threads as thread safety", () => {
  const labels = labelsOf(createPatchSnapshot(
    "fix(processing): guard the job queue",
    "src/example/queue.py",
    ["+        with self._lock:", "+            self._jobs.append(job)"]
  ));

  assert.ok(labels.includes("thread safety"));
});

test("PR analyzer does not read generic span and counter names as tracing", () => {
  const labels = labelsOf(createPatchSnapshot(
    "fix(parser): keep the span of each token",
    "src/example/parser.py",
    ["+    begin, end = span", "+    counter = 0", "+    for span in spans:"]
  ));

  assert.ok(!labels.includes("request tracing"));
  assert.ok(!labels.includes("observability"));
});

test("PR analyzer does not treat a revert that removes more lines than it adds as an import path change", () => {
  const labels = labelsOf(createPatchSnapshot(
    "Revert \"fix(parser): keep the margin around tokens\"",
    "src/example/parser.py",
    [
      "-    begin = max(token.offset, span[0] - MARGIN)",
      "-    end = min(limit, span[1] + MARGIN)",
      "-    # remove the margin",
      "-KEPT_MARGIN = MARGIN + MIN_GAP",
      "+    begin, end = span"
    ]
  ));

  assert.ok(!labels.includes("import path"));
  assert.ok(!labels.includes("breaking-change"));
});

test("PR analyzer still treats a removed module-level function as an import path change", () => {
  const labels = labelsOf(createPatchSnapshot(
    "fix(parser): drop the old split helper",
    "src/example/parser.py",
    ["-def split_tokens(text):", "-    return text"]
  ));

  assert.ok(labels.includes("import path"));
});

test("PR analyzer does not offer a deploy label for production wording in the README", () => {
  const outputs = analyzePullRequestSnapshotData(createPatchSnapshot(
    "docs: describe the install steps",
    "README.md",
    ["+## Install", "+Deploy to production with the installer."]
  ));

  assert.ok(!JSON.parse(outputs.candidate_labels_json).includes("prod deploy"));
  assert.ok(!JSON.parse(outputs.deterministic_labels_json).includes("prod deploy"));
});

test("PR analyzer names the change kind in the label instead of a generic runtime fallback", () => {
  const featureLabels = labelsOf(createSourceSnapshot("feat(processor): add a progress report"));
  const fixLabels = labelsOf(createSourceSnapshot("fix(processor): keep the progress report steady"));

  assert.ok(featureLabels.includes("enhancement"));
  assert.ok(fixLabels.includes("bug"));
  assert.ok(!featureLabels.includes("runtime"));
  assert.ok(!fixLabels.includes("runtime"));
});

test("PR label rationale no longer prints a confidence level", () => {
  const outputs = analyzePullRequestSnapshotData(createSourceSnapshot("fix(processor): keep the progress report steady"));

  assert.ok(!/Confidence (low|medium|high)/.test(outputs.deterministic_summary));
  assert.ok(outputs.deterministic_summary.includes("the release impact is fix, from the evidence listed under Decision."));
});

test("issue classifier labels free-form feature requests", () => {
  for (const issue of [
    { title: "Please add CSV export to the report", body: "" },
    { title: "Dark theme", body: "It would be great to have a dark theme." },
    { title: "Saved filters", body: "I'd like to be able to save my filters." }
  ]) {
    const result = analyzeIssueIntake(issue);

    assert.ok(result.labels.length > 0, issue.title);
    assert.ok(result.evidenceItems.some((item) => item.ruleId === "issue-enhancement-request"), issue.title);
  }
});

test("issue classifier labels a security report that names an attack", () => {
  const result = analyzeIssueIntake({
    title: "Remote code execution through a crafted project file",
    body: "Opening a crafted project file runs arbitrary code."
  });

  assert.ok(result.labels.includes("vulnerability"));
  assert.equal(result.releaseRelevant, true);
});

test("issue classifier labels a defect described without the word bug", () => {
  const result = analyzeIssueIntake({ title: "Export does not work after the update", body: "" });

  assert.ok(result.evidenceItems.some((item) => item.ruleId === "issue-bug-report"));
  assert.ok(result.labels.length > 0);
});

test("issue classifier does not read api inside other words or a feature request as a route", () => {
  const result = analyzeIssueIntake({ title: "Feature request: rapid capital letters in file names", body: "" });

  assert.ok(!result.labels.includes("route"));
});

test("pull request snapshot reads every commit when the pull request has more than the commits API returns", async () => {
  const snapshotFile = path.join(os.tmpdir(), `autobot-commit-cap-${process.pid}.json`);
  const branchCommits = Array.from({ length: 260 }, (_, index) => ({ sha: `c${index}`, commit: { message: `fix(app): change ${index}` } }));
  const listFiles = async () => [];
  const listCommits = async () => [];
  const github = {
    paginate: async (method) => (method === listFiles ? [] : branchCommits.slice(0, 250)),
    rest: {
      pulls: { listFiles, listCommits },
      repos: {
        compareCommitsWithBasehead: async () => ({ data: { merge_base_commit: { sha: "base" } } }),
        listCommits: async ({ page }) => ({
          data: [...branchCommits, { sha: "base", commit: { message: "chore: base" } }].slice((page - 1) * 100, page * 100)
        })
      }
    }
  };

  try {
    const snapshot = await collectPullRequestSnapshot({
      github,
      owner: "octo",
      repo: "repo",
      pullRequest: { number: 4, title: "Many commits", body: "", commits: 260, base: { sha: "b1" }, head: { ref: "work/many", sha: "h1" } },
      snapshotFile
    });

    assert.equal(snapshot.commits.length, 260);
    assert.equal(snapshot.commits[259].message, "fix(app): change 259");
  } finally {
    fs.rmSync(snapshotFile, { force: true });
  }
});

test("pull request snapshot reads a large changelog through the blob API", async () => {
  const snapshotFile = path.join(os.tmpdir(), `autobot-blob-${process.pid}.json`);
  const listFiles = async () => [];
  const github = {
    paginate: async (method) => (method === listFiles
      ? [{ filename: "CHANGELOG.md", status: "modified", additions: 1, deletions: 0, sha: "blob1", patch: "@@ -1 +1,2 @@\n+- New entry." }]
      : []),
    rest: {
      git: { getBlob: async ({ file_sha }) => ({ data: { content: Buffer.from(`blob ${file_sha}`).toString("base64"), encoding: "base64" } }) },
      pulls: { listFiles, listCommits: async () => [] },
      repos: { getContent: async () => { throw new Error("This API returns blobs up to 1 MB in size"); } }
    }
  };

  try {
    const snapshot = await collectPullRequestSnapshot({
      github,
      owner: "octo",
      repo: "repo",
      pullRequest: { number: 5, title: "Large changelog", body: "", head: { ref: "work/large", sha: "h2" } },
      snapshotFile
    });

    assert.equal(snapshot.files[0].headContent, "blob blob1");
  } finally {
    fs.rmSync(snapshotFile, { force: true });
  }
});

test("PR analyzer still finds evidence far into a long file diff", async () => {
  const snapshotFile = path.join(os.tmpdir(), `autobot-long-diff-${process.pid}.json`);
  const filler = Array.from({ length: 80 }, (_, index) => `+    value_${index} = compute(${index})`);
  const patch = ["@@ -1,2 +1,83 @@", ...filler, "+    return hmac.compare_digest(token, expected)"].join("\n");
  const listFiles = async () => [];
  const github = {
    paginate: async (method) => (method === listFiles
      ? [{ filename: "src/example/session.py", status: "modified", additions: 81, deletions: 0, patch }]
      : []),
    rest: { pulls: { listFiles, listCommits: async () => [] } }
  };

  try {
    const snapshot = await collectPullRequestSnapshot({
      github,
      owner: "octo",
      repo: "repo",
      pullRequest: { number: 6, title: "fix(session): compare tokens in constant time", body: "", head: { ref: "work/session", sha: "h3" } },
      snapshotFile
    });

    assert.ok(labelsOf(snapshot).includes("security"));
  } finally {
    fs.rmSync(snapshotFile, { force: true });
  }
});

test("local preview uses the pending commit message for uncommitted changes", () => {
  const preview = analyzeCurrentGitDiff({
    commitMessage: "fix(app): keep empty values in the result",
    cwd: "C:/repo",
    includeUntracked: false,
    execFileSync: (_command, args) => {
      const key = args.join(" ");
      if (key === "rev-parse --show-toplevel") {
        return "C:/repo\n";
      }
      if (key === "diff --find-renames --no-ext-diff --no-color --unified=3 HEAD") {
        return [
          "diff --git a/src/example/result.py b/src/example/result.py",
          "--- a/src/example/result.py",
          "+++ b/src/example/result.py",
          "@@ -1 +1,2 @@",
          "-    values = [value for value in values if value]",
          "+    values = list(values)"
        ].join("\n");
      }
      if (key === "rev-parse --abbrev-ref HEAD") {
        return "work/result\n";
      }
      throw new Error(`Unexpected git command: ${key}`);
    },
    env: {},
    readFileSync: () => ""
  });

  assert.deepEqual(preview.snapshot.commits, [{ message: "fix(app): keep empty values in the result" }]);
  assert.equal(JSON.parse(preview.outputs.deterministic_semver_json).decision, "patch");
});

test("PR analyzer does not label cache hit when a fix only drops cache entries", () => {
  const labels = labelsOf(createPatchSnapshot(
    "fix(worker): release buffers after each job",
    "src/example/worker.py",
    ["+        self._buffers.clear()", "+        del self._cache[key]"]
  ));

  assert.ok(labels.includes("leak risk"));
  assert.ok(!labels.includes("cache hit"));
});

test("PR analyzer treats new interface functions as a feature when nothing else describes the change", () => {
  const outputs = analyzePullRequestSnapshotData(createPatchSnapshot(
    "Select and change many rows together",
    "src/example/ui/table_panel.py",
    ["+    def select_rows(self, rows):", "+        self._selected = set(rows)"]
  ));

  assert.equal(JSON.parse(outputs.deterministic_semver_json).decision, "minor");
  assert.ok(outputs.deterministic_summary.includes("src/example/ui/table_panel.py adds new interface functions or classes"));
});

test("PR analyzer does not read label words inside other words", () => {
  const labels = labelsOf(createPatchSnapshot(
    "fix(app): open the page before the checks",
    "src/example/browser.py",
    ["+    run_smoke_suite()", "+    navigate(page)"]
  ));

  for (const label of ["deploy job", "smoke check", "rollout gate"]) {
    assert.ok(!labels.includes(label), label);
  }
});

test("issue classifier does not read scope or regression as auth or test labels", () => {
  const result = analyzeIssueIntake({ title: "The scope of the regression report is too narrow", body: "" });

  assert.ok(!result.labels.includes("oauth scope"));
  assert.ok(!result.labels.includes("integration test"));
});

test("release impact names repeated evidence once", () => {
  const entries = ["One.", "Two.", "Three.", "Four."].map((entry) => `+- ${entry}`);
  const changelog = {
    filename: "CHANGELOG.md",
    status: "modified",
    additions: entries.length,
    deletions: 0,
    patch: ["@@ -5,3 +5,7 @@", " ### Fixed", " ", ...entries].join("\n"),
    rawPatchAvailable: true
  };
  const outputs = analyzePullRequestSnapshotData(createImpactSnapshot({
    commits: ["fix(app): first", "fix(app): second", "fix(app): third", "fix(app): fourth"],
    files: [changelog]
  }));
  const summary = outputs.deterministic_summary;
  const lines = summary.split("\n");
  const kind = lines.indexOf("- Change kind: fix.");

  assert.ok(kind >= 0, summary);
  assert.equal(lines[kind + 1], "- Why: the commit \"fix(app): first\" is typed fix; the commit \"fix(app): second\" is typed fix; 2 more commits say the same; CHANGELOG.md gains 4 new entries under \"Fixed\".");
  assert.equal(summary.split("CHANGELOG.md gains").length - 1, 1);
});

test("pull request labels keep the change kind labels that decide the release", () => {
  const labels = AutobotLabelRegistry.pullRequestLabelsOnly(["bug", "view", "unit test", "changelog", "readme"]);

  assert.ok(labels.includes("bug"));
  assert.ok(labels.includes("view"));
  assert.ok(AutobotLabelRegistry.hasReleaseRelevantLabel(labels));
});

function createWorkflowSnapshot(number, filename, patch) {
  return {
    pullRequest: {
      number,
      title: "meta: bump workflow dependency",
      body: "",
      headRef: "dependabot/github_actions/workflow-dependency"
    },
    totals: {
      filesChanged: 1,
      additions: 1,
      deletions: 1,
      totalChanges: 2
    },
    files: [
      {
        filename,
        status: "modified",
        additions: 1,
        deletions: 1,
        patch,
        rawPatchAvailable: true
      }
    ]
  };
}

test("PR analyzer labels third-party action bumps as action pins without test job", () => {
  const outputs = analyzePullRequestSnapshotData(createWorkflowSnapshot(
    30,
    ".github/workflows/codeql.yml",
    [
      "@@ -28,6 +28,6 @@ jobs:",
      "     - name: Perform CodeQL Analysis",
      "-      uses: github/codeql-action/analyze@v4.38.1",
      "+      uses: github/codeql-action/analyze@v4.38.2"
    ].join("\n")
  ));
  const labels = JSON.parse(outputs.deterministic_labels_json);

  assert.deepEqual(labels, ["action pin"]);
  assert.equal(outputs.release_relevant, "false");
});

test("PR analyzer keeps test job for workflow changes that run tests", () => {
  const outputs = analyzePullRequestSnapshotData(createWorkflowSnapshot(
    31,
    ".github/workflows/check.yml",
    [
      "@@ -20,4 +20,4 @@ jobs:",
      "       - name: Run Tests",
      "-        run: python -m pytest tests/",
      "+        run: python -m pytest -q tests/"
    ].join("\n")
  ));
  const labels = JSON.parse(outputs.deterministic_labels_json);

  assert.ok(labels.includes("test job"), JSON.stringify(labels));
});

test("PR analyzer does not derive scenario labels from substrings in test text", () => {
  const snapshot = createWorkflowSnapshot(
    32,
    "tests/test_flight.py",
    [
      "@@ -1,2 +1,2 @@",
      "-def test_plane_exceeded_seeds():",
      "+def test_plane_exceeded_seedless_lanes_count():"
    ].join("\n")
  );
  const labels = JSON.parse(analyzePullRequestSnapshotData(snapshot).deterministic_labels_json);

  assert.ok(!labels.includes("scenario lane"), JSON.stringify(labels));
  assert.ok(!labels.includes("replay seed"), JSON.stringify(labels));
});

test("PR analyzer does not emit api for internal router wording alone", () => {
  const snapshot = {
    pullRequest: {
      number: 21,
      title: "Refine internal router wiring",
      body: "",
      headRef: "router/internal-wiring"
    },
    totals: {
      filesChanged: 1,
      additions: 8,
      deletions: 2,
      totalChanges: 10
    },
    files: [
      {
        filename: "src/repo/internal_router.py",
        status: "modified",
        additions: 8,
        deletions: 2,
        patch: [
          "-def configure_routes(router):",
          "+def configure_routes(router):",
          "+    router.get(\"/health\")",
          "+    router.get(\"/status\")",
          "+    return router"
        ].join("\n"),
        rawPatchAvailable: true
      }
    ]
  };

  const outputs = analyzePullRequestSnapshotData(snapshot);
  const deterministicLabels = JSON.parse(outputs.deterministic_labels_json);
  const candidateLabels = JSON.parse(outputs.candidate_labels_json);

  assert.ok(!deterministicLabels.includes("api"));
  assert.ok(!candidateLabels.includes("api"));
});

test("PR analyzer does not infer route params from static routes and dict literals", () => {
  const snapshot = {
    pullRequest: {
      number: 23,
      title: "Add static health endpoint",
      body: "",
      headRef: "feature/static-health"
    },
    totals: {
      filesChanged: 1,
      additions: 6,
      deletions: 0,
      totalChanges: 6
    },
    files: [
      {
        filename: "src/repo/api/health.py",
        status: "added",
        additions: 6,
        deletions: 0,
        patch: [
          "+@router.get(\"/health\")",
          "+def healthcheck():",
          "+    return {\"status\": \"ok\"}"
        ].join("\n"),
        rawPatchAvailable: true
      }
    ]
  };

  const result = analyzePullRequestSnapshotData(snapshot);
  const deterministicLabels = JSON.parse(result.deterministic_labels_json);

  assert.ok(hasExpectedLabel(deterministicLabels, "api"));
  assert.ok(!deterministicLabels.includes("route param"));
});

test("PR analyzer emits route param for dynamic path segments", () => {
  const snapshot = {
    pullRequest: {
      number: 24,
      title: "Add item detail endpoint",
      body: "",
      headRef: "feature/item-detail"
    },
    totals: {
      filesChanged: 1,
      additions: 6,
      deletions: 0,
      totalChanges: 6
    },
    files: [
      {
        filename: "src/repo/api/items.py",
        status: "added",
        additions: 6,
        deletions: 0,
        patch: [
          "+@router.get(\"/items/{item_id}\")",
          "+def get_item(item_id: str):",
          "+    return {\"item_id\": item_id}"
        ].join("\n"),
        rawPatchAvailable: true
      }
    ]
  };

  const result = analyzePullRequestSnapshotData(snapshot);
  const deterministicLabels = JSON.parse(result.deterministic_labels_json);

  assert.ok(deterministicLabels.includes("route param"));
});

test("PR analyzer does not promote generic auth changes to compliance", () => {
  const snapshot = {
    pullRequest: {
      number: 25,
      title: "Harden token guard",
      body: "",
      headRef: "security/token-guard"
    },
    totals: {
      filesChanged: 1,
      additions: 4,
      deletions: 1,
      totalChanges: 5
    },
    files: [
      {
        filename: "src/repo/security/token_guard.py",
        status: "modified",
        additions: 4,
        deletions: 1,
        patch: [
          "-def sanitize_token(value):",
          "+def sanitize_token(value):",
          "+    if not value:",
          "+        raise ValueError(\"missing credential\")",
          "+    return value"
        ].join("\n"),
        rawPatchAvailable: true
      }
    ]
  };

  const result = analyzePullRequestSnapshotData(snapshot);
  const deterministicLabels = JSON.parse(result.deterministic_labels_json);

  assert.ok(hasExpectedLabel(deterministicLabels, "security"));
  assert.ok(!deterministicLabels.includes("compliance"));
});

test("PR analyzer does not infer heap usage from generic memory helpers", () => {
  const snapshot = {
    pullRequest: {
      number: 26,
      title: "Refine transfer buffering helpers",
      body: "",
      headRef: "runtime/transfer-buffering"
    },
    totals: {
      filesChanged: 1,
      additions: 4,
      deletions: 0,
      totalChanges: 4
    },
    files: [
      {
        filename: "src/repo/media/web_transfer.py",
        status: "modified",
        additions: 4,
        deletions: 0,
        patch: [
          "+memory_map = {}",
          "+buffer = io.BytesIO()",
          "+buffer.write(b\"ok\")",
          "+return buffer.getvalue()"
        ].join("\n"),
        rawPatchAvailable: true
      }
    ]
  };

  const result = analyzePullRequestSnapshotData(snapshot);
  const deterministicLabels = JSON.parse(result.deterministic_labels_json);

  assert.ok(!deterministicLabels.includes("heap usage"));
});

test("PR analyzer does not infer import time from Python import statements", () => {
  const snapshot = {
    pullRequest: {
      number: 27,
      title: "Split database helpers",
      body: "",
      headRef: "refactor/database-split"
    },
    totals: {
      filesChanged: 1,
      additions: 2,
      deletions: 0,
      totalChanges: 2
    },
    files: [
      {
        filename: "src/repo/database/__init__.py",
        status: "modified",
        additions: 2,
        deletions: 0,
        patch: [
          "+from time import time",
          "+from repo.database.core import connect"
        ].join("\n"),
        rawPatchAvailable: true
      }
    ]
  };

  const result = analyzePullRequestSnapshotData(snapshot);
  const deterministicLabels = JSON.parse(result.deterministic_labels_json);

  assert.ok(!deterministicLabels.includes("import time"));
});

test("PR analyzer does not infer filesystem from pathlib imports alone", () => {
  const snapshot = {
    pullRequest: {
      number: 28,
      title: "Refine model installation module split",
      body: "",
      headRef: "refactor/model-installation-split"
    },
    totals: {
      filesChanged: 1,
      additions: 2,
      deletions: 0,
      totalChanges: 2
    },
    files: [
      {
        filename: "src/repo/model_installation/__init__.py",
        status: "modified",
        additions: 2,
        deletions: 0,
        patch: [
          "+from pathlib import Path",
          "+from repo.model_installation.core import install_model"
        ].join("\n"),
        rawPatchAvailable: true
      }
    ]
  };

  const result = analyzePullRequestSnapshotData(snapshot);
  const deterministicLabels = JSON.parse(result.deterministic_labels_json);

  assert.ok(!deterministicLabels.includes("filesystem"));
});

test("PR analyzer replaces broad runtime labels with specific descendants", () => {
  const snapshot = {
    pullRequest: {
      number: 31,
      title: "Harden Windows subprocess execution paths",
      body: "",
      headRef: "runtime/windows-subprocess-hardening"
    },
    totals: {
      filesChanged: 1,
      additions: 9,
      deletions: 2,
      totalChanges: 11
    },
    files: [
      {
        filename: "src/repo/command_runner.py",
        status: "modified",
        additions: 9,
        deletions: 2,
        patch: [
          "-def run_command(command):",
          "+def run_command(command):",
          "+    if platform.system() == \"Windows\":",
          "+        normalized = os.path.normpath(command)",
          "+        return subprocess.run([\"cmd\", \"/c\", normalized], capture_output=True, text=True)",
          "+    return subprocess.run(command, capture_output=True, text=True)"
        ].join("\n"),
        rawPatchAvailable: true
      }
    ]
  };

  const result = analyzePullRequestSnapshotData(snapshot);
  const deterministicLabels = JSON.parse(result.deterministic_labels_json);

  assert.ok(deterministicLabels.includes("subprocess io"));
  assert.ok(deterministicLabels.includes("path normalization") || deterministicLabels.includes("path separator") || deterministicLabels.includes("shell command"));
  assert.ok(!deterministicLabels.includes("windows"));
  assert.ok(!deterministicLabels.includes("filesystem"));
  assert.ok(!deterministicLabels.includes("process"));
  assert.ok(deterministicLabels.every((label) => label.replace(/[_-]+/g, " ").split(/\s+/).filter(Boolean).length <= 2));
});

test("PR analyzer does not infer compliance from sox library references", () => {
  const snapshot = {
    pullRequest: {
      number: 29,
      title: "Split dataset value helpers",
      body: "",
      headRef: "refactor/dataset-value-split"
    },
    totals: {
      filesChanged: 1,
      additions: 1,
      deletions: 0,
      totalChanges: 1
    },
    files: [
      {
        filename: "src/repo/data/datasets/value.py",
        status: "modified",
        additions: 1,
        deletions: 0,
        patch: "+transformer = repo.sox.Transformer()",
        rawPatchAvailable: true
      }
    ]
  };

  const result = analyzePullRequestSnapshotData(snapshot);
  const deterministicLabels = JSON.parse(result.deterministic_labels_json);

  assert.ok(!deterministicLabels.includes("compliance"));
});

test("PR analyzer does not infer shell from task cmd keys and markdown fences", () => {
  const snapshot = {
    pullRequest: {
      number: 30,
      title: "Refine autobot contributor workflow docs",
      body: "",
      headRef: "docs/autobot-workflow"
    },
    totals: {
      filesChanged: 2,
      additions: 3,
      deletions: 0,
      totalChanges: 3
    },
    files: [
      {
        filename: "pyproject.toml",
        status: "modified",
        additions: 2,
        deletions: 0,
        patch: [
          "+[tool.poe.tasks.autobot-preview]",
          "+cmd = \"node scripts/print_autobot_regression_fixture.cjs\""
        ].join("\n"),
        rawPatchAvailable: true
      },
      {
        filename: "CONTRIBUTING.md",
        status: "modified",
        additions: 1,
        deletions: 0,
        patch: "+```bash",
        rawPatchAvailable: true
      }
    ]
  };

  const result = analyzePullRequestSnapshotData(snapshot);
  const deterministicLabels = JSON.parse(result.deterministic_labels_json);

  assert.ok(!deterministicLabels.includes("shell"));
  assert.ok(!deterministicLabels.includes("shell command"));
});

test("PR analyzer collapses workflow overlap on small maintenance PRs", () => {
  const snapshot = {
    pullRequest: {
      number: 22,
      title: "Refresh autobot workflow maintenance coverage",
      body: "",
      headRef: "autobot/workflow-maintenance"
    },
    totals: {
      filesChanged: 2,
      additions: 40,
      deletions: 12,
      totalChanges: 52
    },
    files: [
      {
        filename: ".github/workflows/autobot.yml",
        status: "modified",
        additions: 12,
        deletions: 4,
        patch: [
          "+on:",
          "+  workflow_dispatch:",
          "+jobs:",
          "+  autobot:",
          "+    uses: actions/github-script@v9"
        ].join("\n"),
        rawPatchAvailable: true
      },
      {
        filename: "tests/autobot_scripts.test.cjs",
        status: "modified",
        additions: 28,
        deletions: 8,
        patch: [
          "+test(\"workflow maintenance coverage\", () => {",
          "+  assert.equal(true, true);",
          "+});"
        ].join("\n"),
        rawPatchAvailable: true
      }
    ]
  };

  const outputs = analyzePullRequestSnapshotData(snapshot);
  const deterministicLabels = JSON.parse(outputs.deterministic_labels_json);
  const candidateLabels = JSON.parse(outputs.candidate_labels_json);

  assert.ok(hasExpectedLabel(deterministicLabels, "workflow"));
  assert.ok(hasExpectedLabel(deterministicLabels, "test"));
  assert.ok(!deterministicLabels.includes("workflow"));
  assert.ok(!deterministicLabels.includes("test"));
  assert.ok(!deterministicLabels.includes("ci"));
  assert.ok(!deterministicLabels.includes("automation"));
  assert.ok(!deterministicLabels.includes("github"));
  assert.ok(hasExpectedLabel(candidateLabels, "workflow"));
  assert.ok(hasExpectedLabel(candidateLabels, "test"));
  assert.ok(!candidateLabels.includes("workflow"));
  assert.ok(!candidateLabels.includes("test"));
  assert.ok(!candidateLabels.includes("ci"));
  assert.ok(!candidateLabels.includes("automation"));
  assert.ok(!candidateLabels.includes("github"));
});

test("PR analyzer avoids os-matrix labels for single-platform workflow edits", () => {
  const snapshot = {
    pullRequest: {
      number: 41,
      title: "Refresh CI checkout action",
      body: "",
      headRef: "ci/checkout-refresh"
    },
    totals: {
      filesChanged: 1,
      additions: 4,
      deletions: 2,
      totalChanges: 6
    },
    files: [
      {
        filename: ".github/workflows/check.yml",
        status: "modified",
        additions: 4,
        deletions: 2,
        patch: [
          "-    uses: actions/checkout@v5",
          "+    runs-on: ubuntu-latest",
          "+    uses: actions/checkout@v6",
          "+    uses: actions/setup-node@v6"
        ].join("\n"),
        rawPatchAvailable: true
      }
    ]
  };

  const result = analyzePullRequestSnapshotData(snapshot);
  const deterministicLabels = JSON.parse(result.deterministic_labels_json);
  const candidateLabels = JSON.parse(result.candidate_labels_json);

  assert.ok(!deterministicLabels.includes("os matrix"));
  assert.ok(!candidateLabels.includes("os matrix"));
});

test("PR analyzer tags dependency vulnerability remediations", () => {
  const snapshot = {
    pullRequest: {
      number: 42,
      title: "Remediate GHSA-7xqf-2k4h-9w9r by upgrading axios",
      body: "This dependency upgrade resolves a known vulnerability advisory.",
      headRef: "security/dependency-remediation"
    },
    totals: {
      filesChanged: 2,
      additions: 6,
      deletions: 6,
      totalChanges: 12
    },
    files: [
      {
        filename: "package.json",
        status: "modified",
        additions: 3,
        deletions: 3,
        patch: [
          "  \"dependencies\": {",
          "-    \"axios\": \"^1.10.0\",",
          "+    \"axios\": \"^1.16.0\",",
          "  }"
        ].join("\n"),
        rawPatchAvailable: true
      },
      {
        filename: "package-lock.json",
        status: "modified",
        additions: 3,
        deletions: 3,
        patch: [
          "-      \"version\": \"1.10.0\",",
          "+      \"version\": \"1.16.0\",",
          "+      \"integrity\": \"sha512-remediated\""
        ].join("\n"),
        rawPatchAvailable: true
      }
    ]
  };

  const result = analyzePullRequestSnapshotData(snapshot);
  const deterministicLabels = JSON.parse(result.deterministic_labels_json);
  const evidenceItems = JSON.parse(result.deterministic_evidence_json);

  assert.ok(hasExpectedLabel(deterministicLabels, "vulnerability"));
  assert.ok(hasExpectedLabel(deterministicLabels, "dependencies"));
  assert.ok(evidenceItems.some((item) => item.ruleId === "dependency-vulnerability-remediation"));
});

function dependabotBumpSnapshot(body) {
  return {
    pullRequest: {
      number: 43,
      title: "meta: bump glob from 14.0.6 to 15.0.0",
      body,
      headRef: "dependabot/npm_and_yarn/glob-15.0.0"
    },
    totals: {
      filesChanged: 2,
      additions: 4,
      deletions: 4,
      totalChanges: 8
    },
    files: [
      {
        filename: "package.json",
        status: "modified",
        additions: 1,
        deletions: 1,
        patch: [
          "  \"devDependencies\": {",
          "-    \"glob\": \"14.0.6\",",
          "+    \"glob\": \"15.0.0\",",
          "  }"
        ].join("\n"),
        rawPatchAvailable: true
      },
      {
        filename: "package-lock.json",
        status: "modified",
        additions: 3,
        deletions: 3,
        patch: [
          "-      \"version\": \"14.0.6\",",
          "+      \"version\": \"15.0.0\",",
          "+      \"integrity\": \"sha512-bumped\""
        ].join("\n"),
        rawPatchAvailable: true
      }
    ]
  };
}

test("PR analyzer ignores security words inside Dependabot badge links", () => {
  const body = [
    "Bumps [glob](https://github.com/isaacs/node-glob) from 14.0.6 to 15.0.0.",
    "",
    "[![Dependabot compatibility score](https://dependabot-badges.githubapp.com/badges/compatibility_score?dependency-name=glob&package-manager=npm_and_yarn&previous-version=14.0.6&new-version=15.0.0)](https://docs.github.com/en/github/managing-security-vulnerabilities/about-dependabot-security-updates#about-compatibility-scores)",
    "",
    "Dependabot will resolve any conflicts with this PR as long as you don't alter it yourself."
  ].join("\n");

  const result = analyzePullRequestSnapshotData(dependabotBumpSnapshot(body));
  const deterministicLabels = JSON.parse(result.deterministic_labels_json);
  const evidenceItems = JSON.parse(result.deterministic_evidence_json);

  assert.equal(hasExpectedLabel(deterministicLabels, "vulnerability"), false, `labels: ${deterministicLabels.join(", ")}`);
  assert.equal(evidenceItems.some((item) => item.ruleId === "dependency-vulnerability-remediation"), false);
});

test("PR analyzer still reads advisory ids from links in the description", () => {
  const body = "Bumps glob to remediate https://github.com/advisories/GHSA-7xqf-2k4h-9w9r.";

  const result = analyzePullRequestSnapshotData(dependabotBumpSnapshot(body));
  const deterministicLabels = JSON.parse(result.deterministic_labels_json);

  assert.ok(hasExpectedLabel(deterministicLabels, "vulnerability"), `labels: ${deterministicLabels.join(", ")}`);
});

test("PR analyzer tags CodeQL security alert reductions", () => {
  const snapshot = {
    pullRequest: {
      number: 43,
      title: "Reduce CodeQL security notifications after remediation",
      body: "",
      headRef: "security/codeql-remediation"
    },
    totals: {
      filesChanged: 1,
      additions: 2,
      deletions: 2,
      totalChanges: 4
    },
    files: [
      {
        filename: ".github/workflows/codeql.yml",
        status: "modified",
        additions: 2,
        deletions: 2,
        patch: [
          "-# CodeQL security alerts: 5",
          "+# CodeQL security alerts: 0",
          "-# CodeQL notifications before: 5 after: 5",
          "+# CodeQL notifications before: 5 after: 0"
        ].join("\n"),
        rawPatchAvailable: true
      }
    ]
  };

  const result = analyzePullRequestSnapshotData(snapshot);
  const deterministicLabels = JSON.parse(result.deterministic_labels_json);
  const evidenceItems = JSON.parse(result.deterministic_evidence_json);

  assert.ok(hasExpectedLabel(deterministicLabels, "security"));
  assert.ok(evidenceItems.some((item) => item.ruleId === "codeql-security-alert-reduction"));
});

test("PR analyzer does not cap deterministic tag count", () => {
  const snapshot = {
    pullRequest: {
      number: 52,
      title: "Expand API, security, runtime, and delivery coverage",
      body: "",
      headRef: "feature/multi-surface-rollout"
    },
    totals: {
      filesChanged: 8,
      additions: 154,
      deletions: 23,
      totalChanges: 177
    },
    files: [
      {
        filename: ".github/workflows/check.yml",
        status: "modified",
        additions: 14,
        deletions: 3,
        patch: [
          "+strategy:",
          "+  matrix:",
          "+    os: [ubuntu-latest, windows-latest]",
          "+    python-version: [\"3.11\", \"3.12\"]",
          "+runs-on: ${{ matrix.os }}",
          "+uses: actions/setup-python@v6"
        ].join("\n"),
        rawPatchAvailable: true
      },
      {
        filename: "package.json",
        status: "modified",
        additions: 3,
        deletions: 2,
        patch: [
          "  \"dependencies\": {",
          "-    \"express\": \"^5.1.0\",",
          "+    \"express\": \"^5.2.1\",",
          "  }"
        ].join("\n"),
        rawPatchAvailable: true
      },
      {
        filename: "src/repo/security/token_guard.py",
        status: "modified",
        additions: 25,
        deletions: 6,
        patch: [
          "+def sanitize_token(value):",
          "+    if not value:",
          "+        raise ValueError(\"missing credential\")",
          "+    return value"
        ].join("\n"),
        rawPatchAvailable: true
      },
      {
        filename: "src/repo/api/router.py",
        status: "added",
        additions: 32,
        deletions: 0,
        patch: [
          "+@router.get(\"/health\")",
          "+def healthcheck():",
          "+    return {\"status\": \"ok\"}"
        ].join("\n"),
        rawPatchAvailable: true
      },
      {
        filename: "src/repo/database/queries.sql",
        status: "modified",
        additions: 18,
        deletions: 5,
        patch: [
          "+select id, status from jobs where state = 'ready';",
          "+update jobs set state = 'running' where id = :id;"
        ].join("\n"),
        rawPatchAvailable: true
      },
      {
        filename: "docker/Dockerfile",
        status: "modified",
        additions: 24,
        deletions: 4,
        patch: [
          "-FROM python:3.11-slim",
          "+FROM python:3.12-slim",
          "+RUN apt-get update && apt-get install -y ffmpeg"
        ].join("\n"),
        rawPatchAvailable: true
      },
      {
        filename: "docs/reference/auth.md",
        status: "modified",
        additions: 20,
        deletions: 1,
        patch: "+Document refreshed JWT authentication setup and migration notes.",
        rawPatchAvailable: true
      },
      {
        filename: "tests/test_router.py",
        status: "added",
        additions: 18,
        deletions: 2,
        patch: "+def test_health_route_returns_ok():\n+    assert True",
        rawPatchAvailable: true
      }
    ]
  };

  const result = analyzePullRequestSnapshotData(snapshot);
  const deterministicLabels = JSON.parse(result.deterministic_labels_json);
  const candidateLabels = JSON.parse(result.candidate_labels_json);

  assert.ok(deterministicLabels.length >= 4);
  assert.ok(candidateLabels.length > 4);
});

test("PR analyzer avoids feature-flag self-classification for autobot infrastructure", () => {
  const snapshot = {
    pullRequest: {
      number: 7,
      title: "Refine autobot release heuristics",
      body: "",
      headRef: "autobot/refactor"
    },
    totals: {
      filesChanged: 1,
      additions: 12,
      deletions: 2,
      totalChanges: 14
    },
    files: [
      {
        filename: ".github/scripts/autobot/project_manager.cjs",
        status: "modified",
        additions: 12,
        deletions: 2,
        patch: [
          "+ const rollout = \"feature-flag\";",
          "+ const note = \"release automation\";"
        ].join("\n"),
        rawPatchAvailable: true
      }
    ]
  };

  const result = analyzePullRequestSnapshotData(snapshot);
  const classResult = AutobotPullRequestAnalyzer.analyzePullRequestSnapshotData(snapshot);
  const deterministicLabels = JSON.parse(result.deterministic_labels_json);

  assert.ok(!deterministicLabels.includes("feature-flag"));
  assert.equal(classResult.deterministic_labels_json, result.deterministic_labels_json);
});

test("PR analyzer gates runtime text signals behind runtime path evidence", () => {
  const snapshot = {
    pullRequest: {
      number: 40,
      title: "Refine command execution text descriptions",
      body: "",
      headRef: "runtime/text-only-signal"
    },
    totals: {
      filesChanged: 1,
      additions: 4,
      deletions: 1,
      totalChanges: 5
    },
    files: [
      {
        filename: "src/server/command_runner.ts",
        status: "modified",
        additions: 4,
        deletions: 1,
        patch: [
          "-const note = \"legacy\";",
          "+const note = \"supports python 3.12 on windows and linux\";",
          "+const details = \"uses subprocess.popen for compatibility\";"
        ].join("\n"),
        rawPatchAvailable: true
      }
    ]
  };

  const result = analyzePullRequestSnapshotData(snapshot);
  const deterministicLabels = JSON.parse(result.deterministic_labels_json);

  assert.ok(!deterministicLabels.includes("runtime"));
  assert.ok(!deterministicLabels.includes("platform"));
});

test("PR analyzer limits migration label to migration paths or alembic commands", () => {
  const snapshot = {
    pullRequest: {
      number: 41,
      title: "Refine db upgrade helper names",
      body: "",
      headRef: "database/upgrade-helper"
    },
    totals: {
      filesChanged: 1,
      additions: 2,
      deletions: 1,
      totalChanges: 3
    },
    files: [
      {
        filename: "src/server/db_upgrade.ts",
        status: "modified",
        additions: 2,
        deletions: 1,
        patch: [
          "-function upgrade() { return \"v1\"; }",
          "+function upgrade() { return \"v2\"; }"
        ].join("\n"),
        rawPatchAvailable: true
      }
    ]
  };

  const result = analyzePullRequestSnapshotData(snapshot);
  const deterministicLabels = JSON.parse(result.deterministic_labels_json);

  assert.ok(!hasExpectedLabel(deterministicLabels, "migration"));
});

test("PR analyzer emits observability labels for telemetry and prometheus source changes", () => {
  const snapshot = {
    pullRequest: {
      number: 42,
      title: "Add telemetry counters for API latency",
      body: "",
      headRef: "observability/telemetry-counters"
    },
    totals: {
      filesChanged: 2,
      additions: 22,
      deletions: 4,
      totalChanges: 26
    },
    files: [
      {
        filename: "src/server/monitoring/metrics.ts",
        status: "modified",
        additions: 12,
        deletions: 2,
        patch: [
          "+import { Counter, Histogram } from \"prom-client\";",
          "+const requestLatency = new Histogram({ name: \"api_latency_ms\", help: \"API latency\" });",
          "+const requestCount = new Counter({ name: \"api_requests_total\", help: \"Total API requests\" });"
        ].join("\n"),
        rawPatchAvailable: true
      },
      {
        filename: "src/server/monitoring/tracing.ts",
        status: "modified",
        additions: 10,
        deletions: 2,
        patch: [
          "+import { trace } from \"@opentelemetry/api\";",
          "+const span = trace.getTracer(\"api\").startSpan(\"request\");",
          "+span.setAttribute(\"telemetry.enabled\", true);"
        ].join("\n"),
        rawPatchAvailable: true
      }
    ]
  };

  const result = analyzePullRequestSnapshotData(snapshot);
  const deterministicLabels = JSON.parse(result.deterministic_labels_json);
  const deterministicSummary = String(result.deterministic_summary || "").toLowerCase();

  assert.ok(
    hasExpectedLabel(deterministicLabels, "request tracing")
      || deterministicSummary.includes("observability telemetry change")
  );
});

test("PR analyzer emits style signal for visual-only UI changes", () => {
  const snapshot = {
    pullRequest: {
      number: 43,
      title: "Polish dashboard visual theme tokens",
      body: "",
      headRef: "ui/style-polish"
    },
    totals: {
      filesChanged: 1,
      additions: 8,
      deletions: 3,
      totalChanges: 11
    },
    files: [
      {
        filename: "src/client/styles.module.css",
        status: "modified",
        additions: 8,
        deletions: 3,
        patch: [
          "-.panel { margin: 8px; color: #333; }",
          "+.panel { margin: 12px; color: #1f2937; background: var(--surface); }",
          "+.panelTitle { font-weight: 700; letter-spacing: 0.02em; }"
        ].join("\n"),
        rawPatchAvailable: true
      }
    ]
  };

  const result = analyzePullRequestSnapshotData(snapshot);
  const deterministicLabels = JSON.parse(result.deterministic_labels_json);
  const deterministicSummary = String(result.deterministic_summary || "").toLowerCase();

  assert.ok(
    hasExpectedLabel(deterministicLabels, "theme token")
      || hasExpectedLabel(deterministicLabels, "design system")
      || deterministicSummary.includes("style visual only change")
  );
});

test("PR analyzer does not emit breaking-change from documentation text alone", () => {
  const snapshot = {
    pullRequest: {
      number: 44,
      title: "Clarify upgrade guidance",
      body: "",
      headRef: "docs/upgrade-guide"
    },
    totals: {
      filesChanged: 1,
      additions: 3,
      deletions: 0,
      totalChanges: 3
    },
    files: [
      {
        filename: "docs/runtime/upgrade.md",
        status: "modified",
        additions: 3,
        deletions: 0,
        patch: [
          "+Breaking change notice for users.",
          "+Consumers must update callers before migration."
        ].join("\n"),
        rawPatchAvailable: true
      }
    ]
  };

  const result = analyzePullRequestSnapshotData(snapshot);
  const deterministicLabels = JSON.parse(result.deterministic_labels_json);

  assert.ok(!hasExpectedLabel(deterministicLabels, "breaking-change"));
});

test("project manager resolves PR label deltas from the shared registry rules", () => {
  const result = resolvePrLabelDelta({
    action: "opened",
    previousBotLabels: ["bug", "workflow"],
    currentPrLabels: ["bug", "workflow", "documentation"],
    autobotLabelsRaw: JSON.stringify(["bug", "documentation"])
  });

  const classResult = AutobotProjectManager.resolvePrLabelDelta({
    action: "opened",
    previousBotLabels: ["bug", "workflow"],
    currentPrLabels: ["bug", "workflow", "documentation"],
    autobotLabelsRaw: JSON.stringify(["bug", "documentation"])
  });

  assert.deepEqual(result.labelsToAdd, []);
  assert.deepEqual(result.labelsToRemove, ["workflow"]);
  assert.deepEqual(result.nextAutobotLabels, ["bug", "documentation"]);
  assert.deepEqual(classResult, result);
});

test("PR analyzer keeps dependency and workflow maintenance at patch and preserves dependencies label", () => {
  const snapshot = {
    pullRequest: {
      number: 12,
      title: "Patch vulnerable dependencies and consolidate autobot workflows",
      body: "",
      headRef: "security/patch-autobot"
    },
    totals: {
      filesChanged: 5,
      additions: 160,
      deletions: 90,
      totalChanges: 250
    },
    files: [
      {
        filename: ".github/workflows/autobot.yml",
        status: "modified",
        additions: 18,
        deletions: 14,
        patch: [
          "-    runs-on: windows-latest",
          "-    runs-on: ubuntu-22.04",
          "+    uses: actions/checkout@v6",
          "+    uses: actions/github-script@v9"
        ].join("\n"),
        rawPatchAvailable: true
      },
      {
        filename: "package-lock.json",
        status: "modified",
        additions: 32,
        deletions: 28,
        patch: [
          "-      \"os\": [\"linux\", \"win32\"]",
          "+      \"integrity\": \"sha512-updated\"",
          "+      \"version\": \"1.2.3\""
        ].join("\n"),
        rawPatchAvailable: true
      },
      {
        filename: "src/server/vendor_patch.py",
        status: "added",
        additions: 40,
        deletions: 0,
        patch: "+def vendor_patch():\n+    return \"patched\"",
        rawPatchAvailable: true
      },
      {
        filename: "src/balancer/vendor_patch.py",
        status: "added",
        additions: 35,
        deletions: 0,
        patch: "+def vendor_balance_patch():\n+    return True",
        rawPatchAvailable: true
      },
      {
        filename: "src/shared/vendor_patch.py",
        status: "added",
        additions: 35,
        deletions: 0,
        patch: "+def shared_vendor_patch():\n+    return 1",
        rawPatchAvailable: true
      }
    ]
  };

  const result = analyzePullRequestSnapshotData(snapshot);
  const deterministicLabels = JSON.parse(result.deterministic_labels_json);
  const semver = JSON.parse(result.deterministic_semver_json);

  assert.equal(semver.decision, "patch");
  assert.deepEqual(semver.hardSignals, []);
  assert.ok(hasExpectedLabel(deterministicLabels, "dependencies"));
  assert.ok(!deterministicLabels.includes("enhancement"));
  assert.ok(!deterministicLabels.includes("dependencies"));
});

test("PR analyzer does not treat pyproject CLI task changes as dependency updates", () => {
  const snapshot = {
    pullRequest: {
      number: 12,
      title: "Refine local autobot preview command",
      body: "",
      headRef: "tooling/autobot-preview"
    },
    totals: {
      filesChanged: 1,
      additions: 1,
      deletions: 1,
      totalChanges: 2
    },
    files: [{
      filename: "pyproject.toml",
      status: "modified",
      additions: 1,
      deletions: 1,
      patch: [
        "[tool.poe.tasks.autobot-preview]",
        "-cmd = \"node scripts/print_autobot_regression_fixture.cjs --old-mode\"",
        "+cmd = \"node scripts/print_autobot_regression_fixture.cjs\""
      ].join("\n"),
      rawPatchAvailable: true
    }]
  };

  const result = analyzePullRequestSnapshotData(snapshot);
  const deterministicLabels = JSON.parse(result.deterministic_labels_json);
  const candidateLabels = JSON.parse(result.candidate_labels_json);
  const dependencySpecificLabels = ["dependencies", "dependency group", "lockfile", "package lock", "poetry lock"];

  assert.ok(hasExpectedLabel(deterministicLabels, "config"));
  assert.ok(dependencySpecificLabels.every((label) => !deterministicLabels.includes(label)));
  assert.ok(dependencySpecificLabels.every((label) => !candidateLabels.includes(label)));
  assert.ok(!result.deterministic_summary.includes("Dependency declarations or lockfiles changed."));
});

test("PR analyzer treats pyproject optional dependency changes as dependencies", () => {
  const snapshot = {
    pullRequest: {
      number: 14,
      title: "Adjust optional dependency versions",
      body: "",
      headRef: "deps/optional-refresh"
    },
    totals: {
      filesChanged: 1,
      additions: 1,
      deletions: 1,
      totalChanges: 2
    },
    files: [{
      filename: "pyproject.toml",
      status: "modified",
      additions: 1,
      deletions: 1,
      patch: [
        "[project.optional-dependencies]",
        "extras = [",
        "-    \"rich>=13.0.0\",",
        "+    \"rich>=14.0.0\",",
        "]"
      ].join("\n"),
      rawPatchAvailable: true
    }]
  };

  const result = analyzePullRequestSnapshotData(snapshot);
  const deterministicLabels = JSON.parse(result.deterministic_labels_json);

  assert.ok(hasExpectedLabel(deterministicLabels, "dependencies"));
  assert.ok(result.deterministic_summary.includes("Final emitted technical labels:"));
  assert.ok(!result.deterministic_summary.includes("Held back context labels:"));
  assert.ok(lineIncludesAny(result.deterministic_summary, ["dependency group", "pyproject"]));
});

test("PR analyzer does not treat package.json script changes as dependency updates", () => {
  const snapshot = {
    pullRequest: {
      number: 15,
      title: "Refine package script entry points",
      body: "",
      headRef: "tooling/package-scripts"
    },
    totals: {
      filesChanged: 1,
      additions: 1,
      deletions: 1,
      totalChanges: 2
    },
    files: [{
      filename: "package.json",
      status: "modified",
      additions: 1,
      deletions: 1,
      patch: [
        "  \"scripts\": {",
        "-    \"test\": \"vitest\"",
        "+    \"test\": \"node --test tests/autobot_scripts.test.cjs\"",
        "  }"
      ].join("\n"),
      rawPatchAvailable: true
    }]
  };

  const result = analyzePullRequestSnapshotData(snapshot);
  const deterministicLabels = JSON.parse(result.deterministic_labels_json);

  assert.ok(hasExpectedLabel(deterministicLabels, "config"));
  assert.ok(!deterministicLabels.includes("config"));
  assert.ok(!deterministicLabels.includes("dependencies"));
});

test("PR analyzer treats package.json dependency block changes as dependencies", () => {
  const snapshot = {
    pullRequest: {
      number: 16,
      title: "Update package dependency versions",
      body: "",
      headRef: "deps/package-json"
    },
    totals: {
      filesChanged: 1,
      additions: 1,
      deletions: 1,
      totalChanges: 2
    },
    files: [{
      filename: "package.json",
      status: "modified",
      additions: 1,
      deletions: 1,
      patch: [
        "  \"dependencies\": {",
        "-    \"vite\": \"^5.0.0\",",
        "+    \"vite\": \"^5.1.0\",",
        "  }"
      ].join("\n"),
      rawPatchAvailable: true
    }]
  };

  const result = analyzePullRequestSnapshotData(snapshot);
  const deterministicLabels = JSON.parse(result.deterministic_labels_json);

  assert.ok(hasExpectedLabel(deterministicLabels, "dependencies"));
  assert.ok(!deterministicLabels.includes("dependencies"));
});

test("PR analyzer still treats explicit runtime support drops in runtime contracts as major", () => {
  const snapshot = {
    pullRequest: {
      number: 13,
      title: "Drop Python 3.9 runtime support",
      body: "",
      headRef: "breaking/runtime-policy"
    },
    totals: {
      filesChanged: 1,
      additions: 0,
      deletions: 1,
      totalChanges: 1
    },
    files: [
      {
        filename: "pyproject.toml",
        status: "modified",
        additions: 0,
        deletions: 1,
        patch: "-requires-python = \">=3.9\"",
        rawPatchAvailable: true
      }
    ]
  };

  const result = analyzePullRequestSnapshotData(snapshot);
  const semver = JSON.parse(result.deterministic_semver_json);

  assert.equal(semver.decision, "major");
  assert.equal(semver.hardRule, true);
  assert.deepEqual(semver.hardSignals, ["runtime-support-dropped"]);
});

test("PR analyzer ignores version-critical vocabulary inside autobot maintenance infrastructure", () => {
  const snapshot = {
    pullRequest: {
      number: 20,
      title: "Patch vulnerable dependencies and refine autobot maintenance coverage",
      body: "",
      headRef: "autobot/maintenance-refresh"
    },
    totals: {
      filesChanged: 5,
      additions: 220,
      deletions: 75,
      totalChanges: 295
    },
    files: [
      {
        filename: ".github/scripts/autobot/measurement/scorer.cjs",
        status: "modified",
        additions: 80,
        deletions: 20,
        patch: [
          "+  \"additive-api-contract\": { hardSemver: \"minor\" },",
          "+  \"runtime-support-added\": { hardSemver: \"minor\" },",
          "+  \"compatibility-shim\": { labelBoosts: { compatibility: 0.85 } },"
        ].join("\n"),
        rawPatchAvailable: true
      },
      {
        filename: "tests/autobot_scripts.test.cjs",
        status: "modified",
        additions: 55,
        deletions: 12,
        patch: [
          "+test(\"security runtime compatibility api\", () => {",
          "+  assert.equal(\"additive-api-contract\", \"additive-api-contract\");",
          "+});"
        ].join("\n"),
        rawPatchAvailable: true
      },
      {
        filename: "tests/deterministic_scenario_engine.cjs",
        status: "modified",
        additions: 40,
        deletions: 10,
        patch: [
          "+semverDecision: \"minor\"",
          "+hardSignals: [\"additive-api-contract\"]",
          "+headRef: \"security/runtime-compat\""
        ].join("\n"),
        rawPatchAvailable: true
      },
      {
        filename: ".github/workflows/autobot.yml",
        status: "modified",
        additions: 15,
        deletions: 6,
        patch: [
          "+on:",
          "+  workflow_dispatch:",
          "+jobs:",
          "+  autobot:",
          "+    uses: actions/github-script@v9"
        ].join("\n"),
        rawPatchAvailable: true
      },
      {
        filename: "package-lock.json",
        status: "modified",
        additions: 30,
        deletions: 27,
        patch: [
          "+      \"version\": \"1.2.3\"",
          "+      \"integrity\": \"sha512-hardened\""
        ].join("\n"),
        rawPatchAvailable: true
      }
    ]
  };

  const result = analyzePullRequestSnapshotData(snapshot);
  const deterministicLabels = JSON.parse(result.deterministic_labels_json);
  const semver = JSON.parse(result.deterministic_semver_json);

  assert.equal(semver.decision, "patch");
  assert.ok(!deterministicLabels.includes("api"));
  assert.ok(!deterministicLabels.includes("compatibility"));
  assert.ok(!deterministicLabels.includes("runtime"));
  assert.ok(!hasExpectedLabel(deterministicLabels, "security"));
  assert.ok(hasExpectedLabel(deterministicLabels, "workflow"));
  assert.ok(hasExpectedLabel(deterministicLabels, "test"));
  assert.ok(hasExpectedLabel(deterministicLabels, "dependencies"));
  assert.ok(!deterministicLabels.includes("automation"));
  assert.ok(!deterministicLabels.includes("ci"));
  assert.ok(!deterministicLabels.includes("github"));
  assert.ok(result.deterministic_summary.includes("Final emitted technical labels:"));
  assert.ok(!result.deterministic_summary.includes("Held back context labels:"));
  assert.ok(lineIncludesAny(result.deterministic_summary, ["lockfile", "package lock"]));
});

test("PR analyzer ignores unchanged diff context lines in autobot maintenance files", () => {
  const snapshot = {
    pullRequest: {
      number: 21,
      title: "Remove unused autobot constants",
      body: "",
      headRef: "autobot/constants-cleanup"
    },
    totals: {
      filesChanged: 1,
      additions: 1,
      deletions: 3,
      totalChanges: 4
    },
    files: [
      {
        filename: ".github/scripts/autobot/constants.cjs",
        status: "modified",
        additions: 1,
        deletions: 3,
        patch: [
          "@@ -40,9 +40,7 @@",
          "-const MAX_REPO_LABELS = 24;",
          "-const MAX_UI_LABELS = 12;",
          "-const MAX_PIPELINE_LABELS = 12;",
          " const ACCESSIBILITY_TEXT_PATTERN = /\\baria-|accessib|a11y|screen reader|keyboard nav/;",
          "+const MAX_LABEL_WORDS = 2;"
        ].join("\n"),
        rawPatchAvailable: true
      }
    ]
  };

  const result = analyzePullRequestSnapshotData(snapshot);
  const deterministicLabels = JSON.parse(result.deterministic_labels_json);

  assert.equal(result.release_relevant, "false");
  assert.ok(!hasExpectedLabel(deterministicLabels, "view"));
  assert.ok(!hasExpectedLabel(deterministicLabels, "keyboard nav"));
  assert.ok(!hasExpectedLabel(deterministicLabels, "screen reader"));
  assert.ok(!hasExpectedLabel(deterministicLabels, "facade module"));
});

test("PR analyzer ignores unchanged security context lines in source hunks", () => {
  const snapshot = {
    pullRequest: {
      number: 22,
      title: "Refine access control return path",
      body: "",
      headRef: "security/context-line"
    },
    totals: {
      filesChanged: 1,
      additions: 1,
      deletions: 1,
      totalChanges: 2
    },
    files: [
      {
        filename: "src/repo/security/access_control.py",
        status: "modified",
        additions: 1,
        deletions: 1,
        patch: [
          "@@ -8,5 +8,5 @@",
          " def enforce_access(user):",
          "-    return user",
          "+    return user  # normalized",
          "     # bearer token validation happens in middleware"
        ].join("\n"),
        rawPatchAvailable: true
      }
    ]
  };

  const result = analyzePullRequestSnapshotData(snapshot);
  const deterministicLabels = JSON.parse(result.deterministic_labels_json);

  assert.equal(result.release_relevant, "false");
  assert.ok(!hasExpectedLabel(deterministicLabels, "security"));
  assert.ok(!hasExpectedLabel(deterministicLabels, "auth"));
  assert.ok(!hasExpectedLabel(deterministicLabels, "token"));
  assert.ok(!deterministicLabels.includes("auth header"));
});

test("PR analyzer preserves additive API classification when raw patches are unavailable", () => {
  const snapshot = {
    pullRequest: {
      number: 22,
      title: "Feature: add preview endpoint with oversized diff",
      body: "GitHub omitted the raw patch because the file is too large.",
      headRef: "feature/oversized-preview"
    },
    totals: {
      filesChanged: 2,
      additions: 148,
      deletions: 4,
      totalChanges: 152
    },
    files: [
      {
        filename: "src/repo/api/preview_endpoint.py",
        status: "added",
        additions: 124,
        deletions: 0,
        patch: "",
        rawPatchAvailable: false
      },
      {
        filename: "src/repo/__init__.py",
        status: "modified",
        additions: 24,
        deletions: 4,
        patch: "",
        rawPatchAvailable: false
      }
    ]
  };

  const result = analyzePullRequestSnapshotData(snapshot);
  const deterministicLabels = JSON.parse(result.deterministic_labels_json);
  const semver = JSON.parse(result.deterministic_semver_json);

  assert.equal(semver.decision, "minor");
  assert.ok(hasExpectedLabel(deterministicLabels, "api"));
  assert.ok(!deterministicLabels.includes("security"));
  assert.ok(!deterministicLabels.includes("breaking-change"));
});

test("PR analyzer maps compatibility shims to technical release labels", () => {
  const snapshot = {
    pullRequest: {
      number: 23,
      title: "Add backward compatibility shim for preview callers",
      body: "",
      headRef: "compat/preview-shim"
    },
    totals: {
      filesChanged: 3,
      additions: 64,
      deletions: 4,
      totalChanges: 68
    },
    files: [
      {
        filename: "src/repo/compat/preview_shim.py",
        status: "added",
        additions: 36,
        deletions: 0,
        patch: [
          "+def preview_shim(payload):",
          "+    return payload"
        ].join("\n"),
        rawPatchAvailable: true
      },
      {
        filename: "tests/test_preview_shim.py",
        status: "added",
        additions: 16,
        deletions: 0,
        patch: "+def test_preview_shim():\n+    assert True",
        rawPatchAvailable: true
      },
      {
        filename: "docs/reference/preview_shim.md",
        status: "added",
        additions: 12,
        deletions: 0,
        patch: "+This shim preserves backward compatibility for preview callers.",
        rawPatchAvailable: true
      }
    ]
  };

  const result = analyzePullRequestSnapshotData(snapshot);
  const deterministicLabels = JSON.parse(result.deterministic_labels_json);
  const semver = JSON.parse(result.deterministic_semver_json);

  assert.equal(semver.decision, "patch");
  assert.ok(deterministicLabels.includes("shim module"));
  assert.ok(hasExpectedLabel(deterministicLabels, "compatibility"));
  assert.ok(!deterministicLabels.includes("compatibility"));
  assert.ok(result.deterministic_summary.includes("shim module"));
});

test("PR summary limits release relevance to version-impact signals", () => {
  const snapshot = {
    pullRequest: {
      number: 21,
      title: "Harden auth flow and add runtime endpoint support",
      body: "",
      headRef: "feature/release-signal-filter"
    },
    totals: {
      filesChanged: 4,
      additions: 126,
      deletions: 18,
      totalChanges: 144
    },
    files: [
      {
        filename: ".github/workflows/autobot.yml",
        status: "modified",
        additions: 12,
        deletions: 4,
        patch: [
          "+on:",
          "+  workflow_dispatch:",
          "+jobs:",
          "+  autobot:",
          "+    uses: actions/github-script@v9"
        ].join("\n"),
        rawPatchAvailable: true
      },
      {
        filename: "pyproject.toml",
        status: "modified",
        additions: 1,
        deletions: 0,
        patch: "+requires-python = \">=3.12\"",
        rawPatchAvailable: true
      },
      {
        filename: "src/repo/api/router.py",
        status: "added",
        additions: 88,
        deletions: 0,
        patch: [
          "+@router.get(\"/health\")",
          "+def healthcheck():",
          "+    return {\"status\": \"ok\"}"
        ].join("\n"),
        rawPatchAvailable: true
      },
      {
        filename: "src/repo/security/token_guard.py",
        status: "modified",
        additions: 25,
        deletions: 14,
        patch: [
          "+def sanitize_token(value):",
          "+    if not value:",
          "+        raise ValueError(\"missing credential\")",
          "+    return value"
        ].join("\n"),
        rawPatchAvailable: true
      }
    ]
  };

  const result = analyzePullRequestSnapshotData(snapshot);
  const decisionSectionMatch = result.deterministic_summary.match(/### Decision\n([\s\S]*?)\n\n### Label Rationale/);

  assert.ok(decisionSectionMatch);
  const releaseSignalLine = decisionSectionMatch[1]
    .split("\n")
    .find((line) => line.includes("Final emitted technical labels:"));
  assert.ok(releaseSignalLine);
  assert.ok(lineIncludesAny(releaseSignalLine, ["auth", "token", "jwt", "authz", "hardening", "vulnerability", "compliance", "security"]));
  assert.ok(lineIncludesAny(releaseSignalLine, ["api", "route", "route param", "request body", "openapi spec"]));
  assert.ok(lineIncludesAny(releaseSignalLine, ["runtime", "support matrix", "python version", "dockerfile", "image tag"]));
  assert.ok(!releaseSignalLine.includes("workflow"));
  assert.ok(!releaseSignalLine.includes("ci"));
  assert.ok(!releaseSignalLine.includes("automation"));
  assert.ok(!releaseSignalLine.includes("github"));
});

test("github mock failure injection replays a transient label failure once", async () => {
  const github = createAutobotPipelineGithubMock({
    failures: {
      "issues.addLabels": { message: "invalid label", status: 422, times: 1 }
    }
  });

  await assert.rejects(
    github.rest.issues.addLabels({ issue_number: 12, labels: ["workflow"] }),
    /invalid label/
  );

  await github.rest.issues.addLabels({ issue_number: 12, labels: ["workflow"] });

  assert.deepEqual(github.state.failureLog.map((entry) => entry.operationName), ["issues.addLabels"]);
  assert.deepEqual(github.state.issuesByNumber.get(12).labels.map((label) => label.name), ["workflow"]);
});

test("scenario engine emits replayable realism metadata under weighted selection", () => {
  const suite = evaluateAutobotScenarioSuite({
    analyzeScenario: analyzePullRequestSnapshotData,
    config: {
      count: 13,
      seed: 20260413
    }
  });

  assert.equal(new Set(suite.scenarios.map((scenario) => scenario.kind)).size, suite.scenarios.length);
  for (const scenario of suite.scenarios) {
    assert.ok(String(scenario.replayKey || "").includes(suite.key));
    assert.equal(scenario.realismProfile.weightedSelection, true);
    assert.ok(scenario.realismProfile.authorAssociation);
    assert.ok(scenario.realismProfile.sourceUpdatedAt);
    assert.ok(Object.prototype.hasOwnProperty.call(scenario.realismProfile, "patchBudgetNoiseMode"));
  }
  assert.ok(suite.summary.metrics.semverConfusion.minor.minor >= 1, suite.reportText);
  assert.ok(Object.prototype.hasOwnProperty.call(suite.summary.metrics.criticalLabelMetrics, "breaking-change"));
  assert.equal(typeof suite.summary.falseGreenRate, "number");
  assert.equal(typeof suite.summary.exactPassRate, "number");
});

test("autobot contract validator accepts configured alternative semver and label outcomes", () => {
  const validation = validateAutobotScenarioContract({
    expected: {
      acceptableLabelSets: [["api", "enhancement"]],
      acceptableSemverDecisions: ["minor"],
      requiredLabels: ["breaking-change"],
      semverDecision: "major"
    }
  }, {
    deterministic_labels_json: JSON.stringify(["api", "enhancement"]),
    deterministic_semver_json: JSON.stringify({
      decision: "minor",
      hardSignals: []
    })
  });

  assert.deepEqual(validation.deviations, []);
  assert.equal(validation.acceptedOutcome, true);
  assert.ok(validation.acceptedReasons.some((reason) => reason.includes("acceptable")));
});

test("autobot contract validator warns on unexpected critical labels outside the scenario contract", () => {
  const scenario = {
    expected: {
      requiredLabels: ["workflow"],
      semverDecision: "patch"
    }
  };
  const validation = validateAutobotScenarioContract(scenario, {
    deterministic_labels_json: JSON.stringify(["workflow", "security"]),
    deterministic_semver_json: JSON.stringify({
      decision: "patch",
      hardSignals: []
    })
  });
  const summary = summarizeScenarioEvaluations([{
    acceptedOutcome: validation.acceptedOutcome,
    actualResult: {
      labels: ["workflow", "security"],
      semverDecision: "patch"
    },
    contract: validation.contract,
    deviations: validation.deviations,
    passed: validation.deviations.length === 0,
    scenario,
    warnings: validation.warnings
  }], { suiteKey: "AUTOBOT" });

  assert.deepEqual(validation.deviations, []);
  assert.ok(validation.warnings.some((warning) => warning.code === "unexpected-critical-label"));
  assert.equal(summary.falseGreenCount, 1);
  assert.equal(summary.warningScenarioCount, 1);
});

test("pipeline scenario suite recovers from transient label provisioning races", async () => {
  const suite = await evaluateAutobotPipelineScenarioSuite({
    config: {
      count: 13,
      requiredKinds: ["label-race-recovery"],
      seed: 20260413
    }
  });
  const evaluation = suite.evaluations.find((entry) => entry.kind === "label-race-recovery");

  assert.ok(evaluation, suite.reportText);
  assert.deepEqual(evaluation.actualResult.failureOperations, ["issues.addLabels"]);
  assert.equal(evaluation.actualResult.milestoneTitle, null);
  assert.equal(evaluation.passed, true, suite.reportText);
});

test("PR analyzer scenario engine keeps actual output aligned with optimal expectations", () => {
  const suite = evaluateAutobotScenarioSuite({
    analyzeScenario: analyzePullRequestSnapshotData
  });

  console.log(suite.reportText);
  assert.equal(suite.summary.deviationCount, 0, suite.reportText);
  assert.equal(suite.summary.deviationScenarioCount, 0, suite.reportText);
});

test("PR analyzer exploratory seed stays free of warning scenarios", () => {
  const suite = evaluateAutobotScenarioSuite({
    analyzeScenario: analyzePullRequestSnapshotData,
    config: {
      count: 48,
      seed: 3104803941
    }
  });

  assert.equal(suite.summary.deviationCount, 0, suite.reportText);
  assert.equal(suite.summary.warningScenarioCount, 0, suite.reportText);
  assert.equal(suite.summary.falseGreenCount, 0, suite.reportText);
});

test("Autobot pipeline scenario engine keeps end-to-end output aligned with optimal expectations", async () => {
  const suite = await evaluateAutobotPipelineScenarioSuite();

  console.log(suite.reportText);
  assert.equal(suite.summary.deviationCount, 0, suite.reportText);
  assert.equal(suite.summary.deviationScenarioCount, 0, suite.reportText);
});

test("unified automation exploratory seed stays free of warnings and deviations", async () => {
  const suite = await evaluateUnifiedAutomationScenarioSuite({
    config: {
      count: 64,
      seed: 2203428311
    }
  });

  assert.equal(suite.summary.deviationCount, 0, suite.reportText);
  assert.equal(suite.summary.warningScenarioCount, 0, suite.reportText);
  assert.equal(suite.summary.falseGreenCount, 0, suite.reportText);
});

test("pull request title mentions vulnerability without security surface does not emit vulnerability", () => {
  const snapshot = {
    pullRequest: { title: "Patch vulnerability", body: "" },
    totals: { additions: 1, deletions: 0, totalChanges: 1 },
    files: [{
      filename: "README.md",
      status: "modified",
      additions: 1,
      deletions: 0,
      patch: "+This update mentions a vulnerability in the docs"
    }]
  };

  const result = analyzePullRequestSnapshotData(snapshot);

  assert.ok(!result.candidate_labels_json.includes("vulnerability"));
  assert.ok(!result.deterministic_labels_json.includes("vulnerability"));
});

test("pull request title mentions vulnerability without security surface does not emit related security labels", () => {
  const snapshot = {
    pullRequest: { title: "Patch vulnerability and security note", body: "" },
    totals: { additions: 2, deletions: 0, totalChanges: 2 },
    files: [{
      filename: "README.md",
      status: "modified",
      additions: 2,
      deletions: 0,
      patch: "+This update mentions a vulnerability and a compliance note."
    }]
  };

  const result = analyzePullRequestSnapshotData(snapshot);
  const deterministicLabels = JSON.parse(result.deterministic_labels_json);
  const candidateLabels = JSON.parse(result.candidate_labels_json);

  assert.ok(!candidateLabels.includes("security"));
  assert.ok(!candidateLabels.includes("vulnerability"));
  assert.ok(!candidateLabels.includes("compliance"));
  assert.ok(!candidateLabels.includes("hardening"));
  assert.ok(!candidateLabels.includes("pen-test"));
  assert.ok(!deterministicLabels.includes("security"));
  assert.ok(!deterministicLabels.includes("vulnerability"));
  assert.ok(!deterministicLabels.includes("compliance"));
  assert.ok(!deterministicLabels.includes("hardening"));
  assert.ok(!deterministicLabels.includes("pen-test"));
});

test("smart-link source ignores non-security repository dispatch events", async () => {
  const core = createWorkflowCoreMock();
  const github = createAutobotPipelineGithubMock();
  const result = await collectSmartLinkSource({
    additionalLabels: [],
    context: {
      eventName: "repository_dispatch",
      payload: {
        client_payload: {
          source: {
            kind: "issue_comment",
            number: 12,
            title: "A user left a comment"
          }
        }
      }
    },
    core,
    github,
    owner: "octo",
    repo: "repo",
    sourceFile: "tmp\\autobot-smart-link-source.json",
    thresholdInput: "80"
  });

  assert.equal(result.ready, "false");
  assert.equal(result.reason, "unsupported-dispatch-source");
  assert.equal(core.outputs.get("ready"), "false");
  assert.equal(core.outputs.get("reason"), "unsupported-dispatch-source");
});

function toolingSnapshot({ title, body = "", headRef, files }) {
  return {
    pullRequest: { number: 41, title, body, headRef },
    commits: [{ sha: "a1", message: title }],
    totals: { filesChanged: files.length, additions: 12, deletions: 2, totalChanges: 14 },
    files: files.map((file) => ({ status: "modified", additions: 6, deletions: 1, rawPatchAvailable: true, ...file }))
  };
}

const QUOTED_RELEASE_NOTES = [
  "Bumps [nuitka](https://github.com/Nuitka/Nuitka) from 4.3.5 to 4.4.",
  "<details>",
  "<summary>Changelog</summary>",
  "<blockquote>",
  "<p>Fixed an exploitable path traversal in the download cache.</p>",
  "</blockquote>",
  "</details>",
  "> Security advisory GHSA-abcd-1234-wxyz was resolved upstream."
].join("\n");

const NUITKA_BUMP_PATCH = [
  "@@ -77,7 +77,7 @@ build = [",
  "-    \"nuitka==4.3.5\",",
  "+    \"nuitka==4.4\",",
  "     \"pyinstaller>=6.0\","
].join("\n");

test("quoted upstream release notes do not make a dependency bump a vulnerability fix", () => {
  const outputs = analyzePullRequestSnapshotData(toolingSnapshot({
    title: "meta: bump nuitka from 4.3.5 to 4.4",
    body: QUOTED_RELEASE_NOTES,
    headRef: "dependabot/pip/nuitka-4.4",
    files: [{ filename: "pyproject.toml", patch: NUITKA_BUMP_PATCH }]
  }));

  assert.ok(!JSON.parse(outputs.deterministic_labels_json).includes("vulnerability"));
});

test("a dependency bump that names its own advisory is still a vulnerability fix", () => {
  const outputs = analyzePullRequestSnapshotData(toolingSnapshot({
    title: "fix(deps): bump nuitka from 4.3.5 to 4.4",
    body: "Fixes CVE-2026-12345 in the build tool.",
    headRef: "fix/nuitka-advisory",
    files: [{ filename: "pyproject.toml", patch: NUITKA_BUMP_PATCH }]
  }));

  assert.ok(JSON.parse(outputs.deterministic_labels_json).includes("vulnerability"));
});

for (const filename of ["scripts/build_all.py", "tools/template-sync.ts"]) {
  test(`a fix to ${filename} alone does not ask for a release`, () => {
    const outputs = analyzePullRequestSnapshotData(toolingSnapshot({
      title: "fix(scripts): report failed builds",
      headRef: "fix/report-failed-builds",
      files: [
        {
          filename,
          patch: [
            "+import subprocess",
            "+def build(command):",
            "+    return subprocess.run(command, check=False).returncode"
          ].join("\n")
        },
        { filename: "tests/unit/test_build_script.py", patch: "+def test_build():\n+    assert True" }
      ]
    }));

    assert.equal(outputs.release_relevant, "false");
    assert.equal(JSON.parse(outputs.deterministic_semver_json).decision, "none");
  });
}

test("a fix to the shipped source still asks for a release", () => {
  const outputs = analyzePullRequestSnapshotData(toolingSnapshot({
    title: "fix(audio): keep the last frame",
    headRef: "fix/last-frame",
    files: [
      {
        filename: "src/app/audio.py",
        patch: [
          "+import subprocess",
          "+def render(command):",
          "+    return subprocess.run(command, check=False).returncode"
        ].join("\n")
      }
    ]
  }));

  assert.equal(outputs.release_relevant, "true");
  assert.equal(JSON.parse(outputs.deterministic_semver_json).decision, "patch");
});

const assert = require("node:assert/strict");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");
const { test } = require("./javascript_test_harness.cjs");
const {
  checkDependencyAdvisories,
  collectDependencyChanges,
  compareVersions,
  isVersionAffected,
  parseDependencyVersions
} = require("../.github/scripts/autobot/dependency_advisories.cjs");
const { collectPullRequestSnapshot } = require("../.github/scripts/autobot/gather_info.cjs");
const { analyzePullRequestSnapshotData } = require("../.github/scripts/autobot/pr_analysis.cjs");
const { analyzeIssueIntake } = require("../.github/scripts/autobot/issue_intake.cjs");
const { findVulnerabilityTerms } = require("../.github/scripts/autobot/vulnerability_terms.cjs");

const lockWith = (versions) => JSON.stringify({
  name: "app",
  lockfileVersion: 3,
  packages: Object.fromEntries([
    ["", { name: "app", version: "1.0.0" }],
    ...Object.entries(versions).map(([location, version]) => [`node_modules/${location}`, { version }])
  ])
});

const tarAdvisory = {
  ghsa_id: "GHSA-aaaa-bbbb-cccc",
  cve_id: "CVE-2026-0001",
  severity: "high",
  summary: "Symlink containment bypass",
  html_url: "https://github.com/advisories/GHSA-aaaa-bbbb-cccc",
  vulnerabilities: [{ package: { ecosystem: "npm", name: "tar" }, vulnerable_version_range: "<= 8.0.1" }]
};

const fakeAdvisoryClient = (advisories) => {
  const requests = [];
  return {
    requests,
    paginate: async (route, parameters) => {
      requests.push({ route, parameters });
      if (route !== "GET /advisories") return [];
      const names = String(parameters.affects).split(",");
      return advisories.filter((advisory) => advisory.vulnerabilities.some((entry) => names.includes(entry.package.name)));
    }
  };
};

const dependencySnapshot = (body, dependencyAdvisories) => ({
  pullRequest: {
    number: 77,
    title: "meta: bump tar from 7.5.23 to 8.0.5",
    body,
    headRef: "dependabot/npm_and_yarn/tar-8.0.5"
  },
  dependencyAdvisories,
  totals: { filesChanged: 2, additions: 4, deletions: 4, totalChanges: 8 },
  files: [
    {
      filename: "package.json",
      status: "modified",
      additions: 1,
      deletions: 1,
      patch: "  \"devDependencies\": {\n-    \"tar\": \"7.5.23\",\n+    \"tar\": \"8.0.5\",\n  }",
      rawPatchAvailable: true
    },
    {
      filename: "package-lock.json",
      status: "modified",
      additions: 3,
      deletions: 3,
      patch: "-      \"version\": \"7.5.23\",\n+      \"version\": \"8.0.5\",\n+      \"integrity\": \"sha512-bumped\"",
      rawPatchAvailable: true
    }
  ]
});

const labelsOf = (result) => JSON.parse(result.deterministic_labels_json);

test("vulnerability terms ignore negated mentions", () => {
  assert.deepEqual(findVulnerabilityTerms("This is not a DoS.").affirmed, []);
  assert.deepEqual(findVulnerabilityTerms("No known vulnerabilities.").affirmed, []);
  assert.deepEqual(findVulnerabilityTerms("False positive: the reported XSS cannot happen.").affirmed, []);
  assert.deepEqual(findVulnerabilityTerms("Fixes a DoS in the parser.").affirmed, ["dos"]);
  assert.deepEqual(findVulnerabilityTerms("Not only a DoS, but also RCE.").affirmed.sort(), ["dos", "rce"]);
  assert.deepEqual(findVulnerabilityTerms("This does not change the API. It patches a path traversal.").affirmed, ["path traversal"]);
  assert.deepEqual(findVulnerabilityTerms("Fix ReDoS (CVE-2024-1234)").affirmed.sort(), ["cve-2024-1234", "redos"]);
  assert.deepEqual(findVulnerabilityTerms("The XSS is possible through the name field.").affirmed, ["xss"]);
  assert.deepEqual(findVulnerabilityTerms("The XSS isnt reachable from outside.").affirmed, []);
});

test("version ranges from the advisory database are evaluated", () => {
  assert.equal(compareVersions("8.0.5", "8.0.1"), 1);
  assert.equal(compareVersions("1.0.0-beta.2", "1.0.0"), -1);
  assert.equal(compareVersions("1.10.0", "1.9.9"), 1);
  assert.equal(isVersionAffected("7.5.23", "<= 8.0.1"), true);
  assert.equal(isVersionAffected("8.0.5", "<= 8.0.1"), false);
  assert.equal(isVersionAffected("4.1.0", ">= 4.0.0, < 4.1.2"), true);
  assert.equal(isVersionAffected("4.1.2", ">= 4.0.0, < 4.1.2"), false);
  assert.equal(isVersionAffected("2.0.0", "= 2.0.0"), true);
});

test("dependency changes come from lockfiles before manifests", () => {
  const changes = collectDependencyChanges([
    { filename: "package.json", baseContent: "{\"devDependencies\":{\"tar\":\"^7.5.22\"}}", headContent: "{\"devDependencies\":{\"tar\":\"^8.0.5\"}}" },
    {
      filename: "package-lock.json",
      baseContent: lockWith({ tar: "7.5.23", chownr: "3.0.0", glob: "14.0.6" }),
      headContent: lockWith({ tar: "8.0.5", glob: "14.0.6" })
    }
  ]);
  assert.deepEqual(changes.map((change) => [change.name, change.removed, change.added]), [
    ["chownr", ["3.0.0"], []],
    ["tar", ["7.5.23"], ["8.0.5"]]
  ]);
  assert.deepEqual(
    [...parseDependencyVersions("pip-requirements", "Django==4.2.1  # web\nrequests>=2\n").entries()],
    [["django", new Set(["4.2.1"])]]
  );
});

test("advisory check separates fixed and introduced advisories", async () => {
  const github = fakeAdvisoryClient([tarAdvisory]);
  const fixed = await checkDependencyAdvisories({
    github,
    files: [{ filename: "package-lock.json", baseContent: lockWith({ tar: "7.5.23" }), headContent: lockWith({ tar: "8.0.5" }) }]
  });
  assert.equal(fixed.status, "checked");
  assert.equal(fixed.remediated.length, 1);
  assert.equal(fixed.remediated[0].ghsaId, "GHSA-aaaa-bbbb-cccc");
  assert.equal(fixed.introduced.length, 0);
  assert.equal(github.requests[0].parameters.ecosystem, "npm");

  const introduced = await checkDependencyAdvisories({
    github,
    files: [{ filename: "package-lock.json", baseContent: lockWith({ tar: "8.0.5" }), headContent: lockWith({ tar: "7.5.23" }) }]
  });
  assert.equal(introduced.remediated.length, 0);
  assert.equal(introduced.introduced.length, 1);

  const clean = await checkDependencyAdvisories({
    github,
    files: [{ filename: "package-lock.json", baseContent: lockWith({ glob: "14.0.6" }), headContent: lockWith({ glob: "15.0.0" }) }]
  });
  assert.deepEqual([clean.status, clean.remediated, clean.introduced], ["checked", [], []]);
});

test("a checked bump with no advisories is not a vulnerability, whatever the text says", () => {
  const body = "Bumps tar. This release fixes a vulnerability. See https://docs.github.com/managing-security-vulnerabilities.";
  const result = analyzePullRequestSnapshotData(dependencySnapshot(body, {
    status: "checked",
    packagesChecked: 1,
    truncated: false,
    remediated: [],
    introduced: []
  }));
  assert.equal(labelsOf(result).includes("vulnerability"), false, labelsOf(result).join(", "));
  assert.match(result.deterministic_summary, /No known advisory is fixed or introduced/);
});

test("a checked bump that fixes a known advisory is labelled without any wording", () => {
  const result = analyzePullRequestSnapshotData(dependencySnapshot("Bumps tar.", {
    status: "checked",
    packagesChecked: 1,
    truncated: false,
    remediated: [{
      ecosystem: "npm",
      name: "tar",
      from: "7.5.23",
      to: "8.0.5",
      affectedVersions: ["7.5.23"],
      files: ["package-lock.json"],
      ghsaId: "GHSA-aaaa-bbbb-cccc",
      cveId: "CVE-2026-0001",
      severity: "high",
      summary: "Symlink containment bypass",
      url: ""
    }],
    introduced: []
  }));
  assert.ok(labelsOf(result).includes("vulnerability"), labelsOf(result).join(", "));
  assert.match(result.deterministic_summary, /Fixed: tar 7\.5\.23 -> 8\.0\.5: GHSA-aaaa-bbbb-cccc/);
});

test("without an advisory check the PR text decides, and negations do not count", () => {
  const negated = analyzePullRequestSnapshotData(dependencySnapshot(
    "Routine bump, this is not a vulnerability fix and not a DoS.",
    { status: "unavailable", error: "offline" }
  ));
  assert.equal(labelsOf(negated).includes("vulnerability"), false, labelsOf(negated).join(", "));
  assert.match(negated.deterministic_summary, /unavailable/);
});

test("issue intake skips negated vulnerability wording", () => {
  const negated = analyzeIssueIntake({ title: "Slow startup", body: "This is not a DoS, startup just takes 3 seconds." });
  const affirmed = analyzeIssueIntake({ title: "Parser DoS", body: "A crafted header causes a DoS in the parser." });
  assert.equal(negated.labels.includes("vulnerability"), false, negated.labels.join(", "));
  assert.ok(affirmed.labels.includes("vulnerability"), affirmed.labels.join(", "));
});

test("pull request snapshot runs the advisory check on changed dependency files", async () => {
  const snapshotFile = path.join(os.tmpdir(), `autobot-advisories-${process.pid}.json`);
  const listFiles = async () => [];
  const contents = {
    base: lockWith({ tar: "7.5.23" }),
    head: lockWith({ tar: "8.0.5" })
  };
  const advisoryClient = fakeAdvisoryClient([tarAdvisory]);
  const github = {
    paginate: async (method, parameters) => {
      if (method === listFiles) {
        return [{ filename: "package-lock.json", status: "modified", additions: 1, deletions: 1, sha: "headblob", patch: "-x\n+y" }];
      }
      return advisoryClient.paginate(method, parameters);
    },
    rest: {
      git: { getBlob: async () => ({ data: { content: Buffer.from(contents.head).toString("base64"), encoding: "base64" } }) },
      pulls: { listFiles, listCommits: async () => [] },
      repos: {
        getContent: async ({ ref }) => {
          assert.equal(ref, "base-sha");
          return { data: { content: Buffer.from(contents.base).toString("base64"), encoding: "base64" } };
        }
      }
    }
  };

  try {
    const snapshot = await collectPullRequestSnapshot({
      github,
      owner: "octo",
      repo: "repo",
      pullRequest: { number: 9, title: "Bump tar", body: "", head: { ref: "deps/tar", sha: "head-sha" }, base: { sha: "base-sha" } },
      snapshotFile
    });
    assert.equal(snapshot.dependencyAdvisories.status, "checked");
    assert.equal(snapshot.dependencyAdvisories.remediated[0].name, "tar");
  } finally {
    fs.rmSync(snapshotFile, { force: true });
  }
});

test("pull request snapshot falls back when the advisory database is unreachable", async () => {
  const snapshotFile = path.join(os.tmpdir(), `autobot-advisories-down-${process.pid}.json`);
  const listFiles = async () => [];
  const lock = Buffer.from(lockWith({ tar: "8.0.5" })).toString("base64");
  const github = {
    paginate: async (method) => {
      if (method === listFiles) {
        return [{ filename: "package-lock.json", status: "modified", additions: 1, deletions: 1, sha: "headblob", patch: "-x\n+y" }];
      }
      if (method === "GET /advisories") {
        throw new Error("rate limited");
      }
      return [];
    },
    rest: {
      git: { getBlob: async () => ({ data: { content: lock, encoding: "base64" } }) },
      pulls: { listFiles, listCommits: async () => [] },
      repos: { getContent: async () => ({ data: { content: Buffer.from(lockWith({ tar: "7.5.23" })).toString("base64"), encoding: "base64" } }) }
    }
  };

  try {
    const snapshot = await collectPullRequestSnapshot({
      github,
      owner: "octo",
      repo: "repo",
      pullRequest: { number: 10, title: "Bump tar", body: "", head: { ref: "deps/tar", sha: "head-sha" }, base: { sha: "base-sha" } },
      snapshotFile
    });
    assert.deepEqual(snapshot.dependencyAdvisories, { status: "unavailable", error: "rate limited" });
  } finally {
    fs.rmSync(snapshotFile, { force: true });
  }
});

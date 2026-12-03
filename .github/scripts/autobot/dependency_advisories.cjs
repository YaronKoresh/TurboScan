const ADVISORY_NAMES_PER_REQUEST = 25;
const MAX_PACKAGES_CHECKED = 400;
const NPM_LOCK_PATTERN = /(^|\/)(package-lock\.json|npm-shrinkwrap\.json)$/;
const NPM_MANIFEST_PATTERN = /(^|\/)package\.json$/;
const PIP_REQUIREMENTS_PATTERN = /(^|\/)requirements[^/]*\.txt$/;
const NPM_DEPENDENCY_FIELDS = Object.freeze([
  "dependencies",
  "devDependencies",
  "optionalDependencies",
  "peerDependencies"
]);

function dependencyFileKind(filename) {
  const normalized = String(filename || "").toLowerCase();
  if (normalized.includes("node_modules/")) return null;
  if (NPM_LOCK_PATTERN.test(normalized)) return "npm-lock";
  if (NPM_MANIFEST_PATTERN.test(normalized)) return "npm-manifest";
  if (PIP_REQUIREMENTS_PATTERN.test(normalized)) return "pip-requirements";
  return null;
}

function ecosystemForKind(kind) {
  return kind === "pip-requirements" ? "pip" : "npm";
}

function addVersion(versions, name, version) {
  const cleanName = String(name || "").trim();
  const cleanVersion = String(version || "").trim();
  if (!cleanName || !cleanVersion) return;
  if (!versions.has(cleanName)) versions.set(cleanName, new Set());
  versions.get(cleanName).add(cleanVersion);
}

function parseJson(content) {
  try {
    const parsed = JSON.parse(String(content || ""));
    return parsed && typeof parsed === "object" ? parsed : null;
  } catch (error) {
    return null;
  }
}

function collectLegacyLockDependencies(dependencies, versions) {
  for (const [name, entry] of Object.entries(dependencies || {})) {
    if (entry && typeof entry === "object") {
      addVersion(versions, name, entry.version);
      collectLegacyLockDependencies(entry.dependencies, versions);
    }
  }
}

function parseNpmLock(content) {
  const versions = new Map();
  const lock = parseJson(content);
  if (!lock) return versions;
  if (lock.packages && typeof lock.packages === "object") {
    for (const [location, entry] of Object.entries(lock.packages)) {
      const marker = location.lastIndexOf("node_modules/");
      if (marker === -1 || !entry || typeof entry !== "object" || entry.link) continue;
      addVersion(versions, entry.name || location.slice(marker + "node_modules/".length), entry.version);
    }
    return versions;
  }
  collectLegacyLockDependencies(lock.dependencies, versions);
  return versions;
}

function lowestVersionInRange(range) {
  const match = String(range || "").trim().match(/^(?:[\^~]|>=|=)?\s*v?(\d+(?:\.\d+){0,2}(?:-[0-9a-z.-]+)?)$/i);
  return match ? match[1] : "";
}

function parseNpmManifest(content) {
  const versions = new Map();
  const manifest = parseJson(content);
  if (!manifest) return versions;
  for (const field of NPM_DEPENDENCY_FIELDS) {
    for (const [name, range] of Object.entries(manifest[field] || {})) {
      addVersion(versions, name, lowestVersionInRange(range));
    }
  }
  return versions;
}

function parsePipRequirements(content) {
  const versions = new Map();
  for (const rawLine of String(content || "").split(/\r?\n/)) {
    const line = rawLine.replace(/\s+#.*$/, "").trim();
    const match = line.match(/^([a-z0-9][a-z0-9._-]*)(?:\[[^\]]*\])?\s*===?\s*([0-9][^\s;,]*)/i);
    if (match) {
      addVersion(versions, match[1].toLowerCase().replace(/[._]+/g, "-"), match[2]);
    }
  }
  return versions;
}

function parseDependencyVersions(kind, content) {
  if (kind === "npm-lock") return parseNpmLock(content);
  if (kind === "npm-manifest") return parseNpmManifest(content);
  if (kind === "pip-requirements") return parsePipRequirements(content);
  return new Map();
}

function diffDependencyVersions(baseVersions, headVersions) {
  const names = new Set([...baseVersions.keys(), ...headVersions.keys()]);
  const changes = [];
  for (const name of [...names].sort()) {
    const before = baseVersions.get(name) || new Set();
    const after = headVersions.get(name) || new Set();
    const removed = [...before].filter((version) => !after.has(version));
    const added = [...after].filter((version) => !before.has(version));
    if (removed.length > 0 || added.length > 0) {
      changes.push({ name, removed, added });
    }
  }
  return changes;
}

function collectDependencyChanges(files) {
  const byEcosystem = new Map();
  const lockedEcosystems = new Set(
    files
      .filter((file) => dependencyFileKind(file.filename) === "npm-lock")
      .map(() => "npm")
  );
  for (const file of files) {
    const kind = dependencyFileKind(file.filename);
    if (!kind) continue;
    const ecosystem = ecosystemForKind(kind);
    if (kind === "npm-manifest" && lockedEcosystems.has(ecosystem)) continue;
    const changes = diffDependencyVersions(
      parseDependencyVersions(kind, file.baseContent),
      parseDependencyVersions(kind, file.headContent)
    );
    for (const change of changes) {
      const key = `${ecosystem}:${change.name}`;
      const existing = byEcosystem.get(key) || { ecosystem, name: change.name, removed: [], added: [], files: [] };
      existing.removed = [...new Set([...existing.removed, ...change.removed])];
      existing.added = [...new Set([...existing.added, ...change.added])];
      existing.files = [...new Set([...existing.files, file.filename])];
      byEcosystem.set(key, existing);
    }
  }
  return [...byEcosystem.values()];
}

function splitVersion(version) {
  const cleaned = String(version || "").trim().replace(/^v/i, "").split("+")[0];
  const match = cleaned.match(/^(\d+(?:\.\d+)*)(.*)$/);
  if (!match) return { numbers: [], suffix: cleaned.toLowerCase() };
  return {
    numbers: match[1].split(".").map((part) => Number(part)),
    suffix: match[2].replace(/^[-.]/, "").toLowerCase()
  };
}

function compareSuffix(left, right) {
  if (left === right) return 0;
  if (left === "") return 1;
  if (right === "") return -1;
  const leftParts = left.split(/[.-]/);
  const rightParts = right.split(/[.-]/);
  for (let index = 0; index < Math.max(leftParts.length, rightParts.length); index++) {
    const a = leftParts[index];
    const b = rightParts[index];
    if (a === undefined) return -1;
    if (b === undefined) return 1;
    const numericA = /^\d+$/.test(a);
    const numericB = /^\d+$/.test(b);
    if (numericA && numericB && Number(a) !== Number(b)) return Number(a) < Number(b) ? -1 : 1;
    if (numericA !== numericB) return numericA ? -1 : 1;
    if (a !== b) return a < b ? -1 : 1;
  }
  return 0;
}

function compareVersions(leftVersion, rightVersion) {
  const left = splitVersion(leftVersion);
  const right = splitVersion(rightVersion);
  for (let index = 0; index < Math.max(left.numbers.length, right.numbers.length); index++) {
    const a = left.numbers[index] || 0;
    const b = right.numbers[index] || 0;
    if (a !== b) return a < b ? -1 : 1;
  }
  return compareSuffix(left.suffix, right.suffix);
}

function isVersionAffected(version, vulnerableRange) {
  const comparators = String(vulnerableRange || "").split(",").map((part) => part.trim()).filter(Boolean);
  if (comparators.length === 0) return false;
  return comparators.every((comparator) => {
    const match = comparator.match(/^(>=|<=|>|<|=)?\s*(\S+)$/);
    if (!match) return false;
    const order = compareVersions(version, match[2]);
    switch (match[1] || "=") {
      case ">=": return order >= 0;
      case "<=": return order <= 0;
      case ">": return order > 0;
      case "<": return order < 0;
      default: return order === 0;
    }
  });
}

function normalizeAdvisory(advisory, ecosystem) {
  const ranges = new Map();
  for (const vulnerability of advisory.vulnerabilities || []) {
    const pkg = vulnerability.package || {};
    if (String(pkg.ecosystem || "").toLowerCase() !== ecosystem || !pkg.name) continue;
    const name = ecosystem === "pip" ? pkg.name.toLowerCase().replace(/[._]+/g, "-") : pkg.name;
    if (!ranges.has(name)) ranges.set(name, []);
    ranges.get(name).push(String(vulnerability.vulnerable_version_range || ""));
  }
  return {
    ghsaId: String(advisory.ghsa_id || ""),
    cveId: advisory.cve_id ? String(advisory.cve_id) : "",
    severity: String(advisory.severity || "unknown"),
    summary: String(advisory.summary || "").slice(0, 200),
    url: String(advisory.html_url || ""),
    ranges
  };
}

async function fetchAdvisories({ github, ecosystem, names }) {
  const advisories = new Map();
  for (let start = 0; start < names.length; start += ADVISORY_NAMES_PER_REQUEST) {
    const chunk = names.slice(start, start + ADVISORY_NAMES_PER_REQUEST);
    const results = await github.paginate("GET /advisories", {
      ecosystem,
      affects: chunk.join(","),
      per_page: 100
    });
    for (const advisory of results || []) {
      if (advisory && advisory.ghsa_id && !advisory.withdrawn_at) {
        advisories.set(advisory.ghsa_id, normalizeAdvisory(advisory, ecosystem));
      }
    }
  }
  return [...advisories.values()];
}

function affectedBy(advisory, name, versions) {
  const ranges = advisory.ranges.get(name) || [];
  return versions.filter((version) => ranges.some((range) => isVersionAffected(version, range)));
}

function describeFinding(change, advisory, versions) {
  return {
    ecosystem: change.ecosystem,
    name: change.name,
    from: change.removed.join(", "),
    to: change.added.join(", "),
    affectedVersions: versions,
    files: change.files,
    ghsaId: advisory.ghsaId,
    cveId: advisory.cveId,
    severity: advisory.severity,
    summary: advisory.summary,
    url: advisory.url
  };
}

function classifyAdvisories(changes, advisoriesByEcosystem) {
  const remediated = [];
  const introduced = [];
  for (const change of changes) {
    for (const advisory of advisoriesByEcosystem.get(change.ecosystem) || []) {
      const removedHits = affectedBy(advisory, change.name, change.removed);
      const addedHits = affectedBy(advisory, change.name, change.added);
      if (removedHits.length > 0 && addedHits.length === 0) {
        remediated.push(describeFinding(change, advisory, removedHits));
      } else if (addedHits.length > 0 && removedHits.length === 0) {
        introduced.push(describeFinding(change, advisory, addedHits));
      }
    }
  }
  return { remediated, introduced };
}

async function checkDependencyAdvisories({ github, files }) {
  const changes = collectDependencyChanges(files);
  if (changes.length === 0) {
    return { status: "none", packagesChecked: 0, truncated: false, remediated: [], introduced: [] };
  }
  const checked = changes.slice(0, MAX_PACKAGES_CHECKED);
  const advisoriesByEcosystem = new Map();
  for (const ecosystem of new Set(checked.map((change) => change.ecosystem))) {
    const names = checked.filter((change) => change.ecosystem === ecosystem).map((change) => change.name);
    advisoriesByEcosystem.set(ecosystem, await fetchAdvisories({ github, ecosystem, names }));
  }
  return {
    status: "checked",
    packagesChecked: checked.length,
    truncated: changes.length > checked.length,
    ...classifyAdvisories(checked, advisoriesByEcosystem)
  };
}

function describeAdvisoryFinding(finding) {
  const id = [finding.ghsaId, finding.cveId].filter(Boolean).join(" / ");
  const move = finding.to ? `${finding.from || "(new)"} -> ${finding.to}` : `${finding.from} -> (removed)`;
  return `${finding.name} ${move}: ${id} (${finding.severity}) ${finding.summary}`.trim();
}

function describeDependencyAdvisories(result) {
  if (!result || result.status === "none") return [];
  if (result.status !== "checked") {
    return ["Dependency advisory check: unavailable, so vulnerability labels fall back to the PR text."];
  }
  const lines = [
    `Dependency advisory check: ${result.packagesChecked} changed package version(s) checked against the GitHub Advisory Database${result.truncated ? " (list truncated)" : ""}.`
  ];
  if (result.remediated.length === 0 && result.introduced.length === 0) {
    lines.push("No known advisory is fixed or introduced by these version changes.");
  }
  for (const finding of result.remediated) lines.push(`Fixed: ${describeAdvisoryFinding(finding)}`);
  for (const finding of result.introduced) lines.push(`Introduced: ${describeAdvisoryFinding(finding)}`);
  return lines;
}

module.exports = {
  checkDependencyAdvisories,
  classifyAdvisories,
  collectDependencyChanges,
  compareVersions,
  dependencyFileKind,
  describeDependencyAdvisories,
  diffDependencyVersions,
  isVersionAffected,
  parseDependencyVersions
};

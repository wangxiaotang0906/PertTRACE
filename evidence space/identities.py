# -*- coding: utf-8 -*-
"""Shared frozen identity, stable-key, and serialization utilities."""
from pathlib import Path
from collections import defaultdict
import csv, hashlib, json, sqlite3

ROOT = Path(__file__).resolve().parents[1]
TRACE = ROOT / "biological priors/node"
TENSOR = ROOT / "evidence space/node evidence/Compiled Tensor"
CLAIMS = ROOT / "evidence space/node evidence/claims"
RAW = ROOT / "biological priors/edge/raw"


def js(x):
    return json.dumps(x, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def key(prefix, value):
    return prefix + hashlib.sha256(js(value).encode()).hexdigest()[:32]


def rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f, delimiter="\t")


def lst(s):
    if isinstance(s, list):
        return s
    if not s:
        return []
    try:
        return json.loads(s)
    except (ValueError, TypeError):
        return str(s).split("|")


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf8")


def readonly(path):
    c = sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)
    c.row_factory = sqlite3.Row
    return c


class Identities:
    """Resolve against the frozen complete HGNC universe before restricting nodes.

    Unresolved display labels never become approved-symbol aliases. Symbol-only
    TAZ is blocked because historical usage covers TAFAZZIN and WWTR1.
    """

    def __init__(self):
        self.nodes = {r["node_id"]: r for r in rows(TENSOR / "node_index.tsv")}
        self.genes = {r["node_id"]: r for r in rows(TRACE / "datasets/genes.tsv")}
        self.approved = defaultdict(set)
        self.previous = defaultdict(set)
        self.alias = defaultdict(set)
        self.ensembl = defaultdict(set)
        self.ncbi = defaultdict(set)
        self.uniprot = defaultdict(set)
        self.hgnc = {
            r["hgnc_id"]: r for r in rows(TRACE / "raw/reference/hgnc/2026-08-20/hgnc_complete_set.txt")
        }
        for nid, g in self.hgnc.items():
            self.approved[g["symbol"]].add(nid)
            for s in g["prev_symbol"].split("|"):
                if s:
                    self.previous[s].add(nid)
            for s in g["alias_symbol"].split("|"):
                if s:
                    self.alias[s].add(nid)
            for s in g["uniprot_ids"].split("|"):
                if s:
                    self.uniprot[s].add(nid)
        for nid, g in self.genes.items():
            if g["ncbi_gene_id"]:
                self.ncbi[g["ncbi_gene_id"].removeprefix("NCBIGene:")].add(nid)
            for e in lst(g["ensembl_gene_ids"]):
                self.ensembl[e.split(".")[0]].add(nid)
            if not nid.startswith("UNRESOLVED:") and g["approved_symbol"]:
                self.approved[g["approved_symbol"]].add(nid)
        old = readonly(TRACE / "raw/index/trace_local_evidence.sqlite3")
        for r in old.execute("SELECT product_id,gene_id FROM gene_product_gene"):
            for nid in self.ncbi.get(r["gene_id"].removeprefix("NCBIGene:"), []):
                self.uniprot[r["product_id"].removeprefix("UniProtKB:")].add(nid)
        old.close()

    def resolve(self, identifier, namespace="symbol"):
        if namespace == "gene_symbol":
            namespace = "symbol"
        s = str(identifier).strip()
        method = namespace
        candidate = set()
        if namespace == "node_id":
            candidate = {s} if s in self.nodes else set()
        elif namespace == "symbol":
            if s == "TAZ":
                return (
                    None,
                    "ambiguous_historical_TAZ",
                    sorted(self.previous[s] | self.alias[s] | self.approved[s]),
                )
            if self.approved.get(s):
                candidate = self.approved[s]
                method = "approved_symbol"
            elif self.previous.get(s):
                candidate = self.previous[s] | self.alias.get(s, set())
                method = "unique_historical_symbol"
            else:
                candidate = self.alias.get(s, set())
                method = "unique_alias_symbol"
        elif namespace == "ensembl":
            candidate = self.ensembl.get(s.split(".")[0], set())
        elif namespace == "ncbi":
            candidate = self.ncbi.get(s.removeprefix("NCBIGene:"), set())
        elif namespace == "uniprot":
            candidate = self.uniprot.get(s.removeprefix("UniProtKB:"), set())
        else:
            raise ValueError(namespace)
        if len(candidate) != 1:
            return None, ("unmapped" if not candidate else "ambiguous"), sorted(candidate)
        nid = next(iter(candidate))
        if nid not in self.nodes:
            return None, "outside_TRACE", sorted(candidate)
        return nid, method, [nid]


RELATIONS = {
    "functional_association": dict(
        group="gg",
        directed=False,
        source_variable="gene_product",
        target_variable="gene_product",
        tier="computational",
        meaning="STRING functional association; neither direction nor physical binding or regulation is entailed",
    ),
    "candidate_regulates_expression_of": dict(
        group="gg",
        directed=True,
        source_variable="putative_TF_gene_product",
        target_variable="gene_expression",
        tier="computational",
        meaning="CellOracle promoter motif candidate; expression response, TF occupancy and sign are unverified",
    ),
    "regulates_expression_of": dict(
        group="gg",
        directed=True,
        source_variable="regulator_gene_product",
        target_variable="gene_expression",
        tier="curated",
        meaning="Curated expression regulation; exact molecular readout and directness stay in each claim",
    ),
    "regulates_activity_of": dict(
        group="gg",
        directed=True,
        source_variable="regulator_gene_product",
        target_variable="protein_activity",
        tier="curated",
        meaning="Curated regulation of gene product activity, not RNA expression",
    ),
    "regulates_abundance_of": dict(
        group="gg",
        directed=True,
        source_variable="regulator_gene_product",
        target_variable="protein_abundance",
        tier="curated",
        meaning="Curated regulation of protein quantity/stability; no automatic RNA-expression inference",
    ),
    "causally_regulates": dict(
        group="gg",
        directed=True,
        source_variable="regulator_gene_product",
        target_variable="activity_or_quantity_unspecified",
        tier="curated",
        meaning="Curated causal effect with target variable unspecified in effect field",
    ),
    "forms_complex_with": dict(
        group="gg",
        directed=False,
        source_variable="gene_product",
        target_variable="gene_product",
        tier="curated",
        meaning="Complex association; not necessarily a direct binary physical contact",
    ),
    "association_unspecified": dict(
        group="gg",
        directed=False,
        source_variable="gene_product",
        target_variable="gene_product",
        tier="curated",
        meaning="Source relation/effect unspecified; no direction, sign or regulatory conclusion",
    ),
    "modifies_gene_product": dict(
        group="gg",
        directed=True,
        source_variable="regulator_gene_product",
        target_variable="protein_modification_state",
        tier="curated",
        meaning="Curated molecular modification; activity effect and expression effect remain unknown",
    ),
    "binds_gene_product": dict(
        group="gg",
        directed=False,
        source_variable="gene_product",
        target_variable="gene_product",
        tier="curated",
        meaning="Curated binding mechanism; activity effect and expression effect remain unknown",
    ),
    "member_of_pathway": dict(
        group="gp",
        directed=True,
        source_variable="gene_product",
        target_variable="pathway_membership",
        tier="curated",
        meaning="Reactome lowest-level pathway/subset membership; neither pathway activation nor inhibition",
    ),
    "subpathway_of": dict(
        group="pp",
        directed=True,
        source_variable="pathway",
        target_variable="pathway",
        tier="curated",
        meaning="Child pathway to parent pathway; not causal activation",
    ),
}


def signor_relation(details):
    effect = details.get("EFFECT", "").lower().strip()
    sign = (
        "positive"
        if effect.startswith("up-regulates")
        else "negative"
        if effect.startswith("down-regulates")
        else "not_applicable"
    )
    if effect.endswith("activity"):
        rel = "regulates_activity_of"
    elif effect.endswith("by expression") or effect.endswith("by repression"):
        rel = "regulates_expression_of"
    elif "quantity" in effect:
        rel = "regulates_abundance_of"
    elif effect in ["up-regulates", "down-regulates"]:
        rel = "causally_regulates"
    elif effect == "form complex":
        rel = "forms_complex_with"
    elif details.get("MECHANISM") in [
        "phosphorylation",
        "dephosphorylation",
        "ubiquitination",
        "methylation",
    ]:
        rel = "modifies_gene_product"
        sign = "unknown"
    elif details.get("MECHANISM") == "binding":
        rel = "binds_gene_product"
    elif details.get("MECHANISM") == "transcriptional regulation":
        rel = "regulates_expression_of"
        sign = "unknown"
    else:
        rel = "association_unspecified"
    return rel, sign


def edge_identity(source, predicate, target):
    if not RELATIONS[predicate]["directed"] and target < source:
        source, target = target, source
    pair = source + "--" + target
    return key("EDGE:", (source, predicate, target)), source, target, pair

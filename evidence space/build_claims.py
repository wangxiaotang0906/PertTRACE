"""Build the Atomic Claim Ledger from the frozen annotation index and reviewed literature."""
from pathlib import Path
import argparse, csv, datetime, gzip, hashlib, io, json, re, sqlite3, zipfile
from collections import Counter, defaultdict

ROOT = Path(__file__).resolve().parents[1] / "biological priors/node"
RAW = ROOT / "raw"


def j(x):
    return json.dumps(x, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f, delimiter="\t")


def lst(value):
    if isinstance(value, list):
        return value
    if not value:
        return []
    try:
        return json.loads(value)
    except (ValueError, TypeError):
        return str(value).split("|")


def freeze_sources():
    frozen_manifest = RAW / "source_manifest.json"
    if frozen_manifest.exists():
        # A distributed TRACE snapshot is self-contained for evidence
        # recompilation; the original project/demo directories are bootstrap
        # inputs only. Verify every frozen byte against its receipt again.
        receipts = json.loads(frozen_manifest.read_text(encoding="utf-8"))
        for receipt in receipts:
            if receipt["status"] not in ["downloaded", "verified_reused"]:
                raise ValueError("Unverified frozen source: " + receipt["resource_id"])
            path = ROOT / receipt["path"].replace("\\", "/")
            if not path.is_file() or sha(path) != receipt["sha256"]:
                raise ValueError("Frozen source hash mismatch: " + str(path))
        conn = sqlite3.connect(
            "file:" + str(RAW / "index/trace_local_evidence.sqlite3") + "?mode=ro", uri=True
        )
        indexed = dict(conn.execute("SELECT resource_id,sha256 FROM source_resource"))
        for receipt in receipts:
            if receipt["resource_id"] in indexed and indexed[receipt["resource_id"]] != receipt["sha256"]:
                raise ValueError("Frozen index source hash disagrees: " + receipt["resource_id"])
        if conn.execute("PRAGMA quick_check").fetchone()[0] != "ok":
            raise ValueError("Frozen index integrity check failed")
        conn.close()
        return receipts
    raise FileNotFoundError(frozen_manifest)


EXP = {"EXP", "IDA", "IPI", "IMP", "IGI", "IEP", "HTP", "HDA", "HMP", "HGI", "HEP", "HPI"}
CURATED = {"TAS", "IC", "IBA", "IBD", "IKR", "IRD", "ISS", "ISO", "ISA", "ISM", "IGC", "RCA"}


def rank(code):
    return 3 if code in EXP else 2 if code in CURATED else 1 if code == "IEA" else 0


SCHEMA = """
CREATE TABLE node(node_id TEXT PRIMARY KEY,node_type TEXT,symbol TEXT,name TEXT,metadata_json TEXT);
CREATE TABLE source(resource_id TEXT PRIMARY KEY,metadata_json TEXT);
CREATE TABLE claim(claim_id TEXT PRIMARY KEY,subject TEXT,predicate TEXT,object_id TEXT,object_label TEXT,polarity TEXT,evidence_rank INTEGER,resource_id TEXT,locator TEXT,references_json TEXT,context_json TEXT,details_json TEXT,proposition_id TEXT);
CREATE INDEX claim_subject ON claim(subject);
CREATE INDEX claim_object ON claim(object_id);
CREATE INDEX claim_proposition ON claim(proposition_id);
CREATE TABLE document(document_id TEXT PRIMARY KEY,node_id TEXT,document_type TEXT,text TEXT,resource_id TEXT,locator TEXT,metadata_json TEXT);
CREATE INDEX document_node ON document(node_id);
CREATE TABLE edge(source TEXT,predicate TEXT,target TEXT,claim_id TEXT);
CREATE TABLE metadata(key TEXT PRIMARY KEY,value TEXT);
"""


def build(OUT):
    OUT.mkdir(parents=True, exist_ok=False)
    receipts = freeze_sources()
    available = {s["resource_id"] for s in receipts if s["status"] in ["downloaded", "verified_reused"]}
    genes = list(rows(ROOT / "datasets/genes.tsv"))
    old = sqlite3.connect("file:" + str(RAW / "index/trace_local_evidence.sqlite3") + "?mode=ro", uri=True)
    old.row_factory = sqlite3.Row
    dest = OUT / "trace.sqlite3"
    db = sqlite3.connect(dest)
    db.executescript(SCHEMA)
    db.execute("PRAGMA journal_mode=MEMORY")
    db.execute("PRAGMA synchronous=OFF")
    for s in receipts:
        db.execute("INSERT INTO source VALUES(?,?)", (s["resource_id"], j(s)))
    bygene = {}
    byens = defaultdict(set)
    bysym = defaultdict(set)
    byprotein = defaultdict(set)
    for g in genes:
        nid = g["node_id"]
        ncbi = g.get("ncbi_gene_id", "").removeprefix("NCBIGene:")
        if ncbi:
            bygene["NCBIGene:" + ncbi] = nid
        for e in lst(g.get("ensembl_gene_ids")):
            byens[e.split(".")[0]].add(nid)
        # A retained display label on an unresolved historical feature is not
        # an authoritative symbol join. TRRUST's symbol-only records may attach
        # only to an identity-resolved approved symbol.
        if not nid.startswith("UNRESOLVED:") and g.get("approved_symbol"):
            bysym[g["approved_symbol"]].add(nid)
        db.execute(
            "INSERT INTO node VALUES(?,?,?,?,?)", (nid, "gene", g.get("symbol", ""), g.get("name", ""), j(g))
        )
    for record in old.execute("SELECT product_id,gene_id FROM gene_product_gene"):
        if record["gene_id"] in bygene:
            byprotein[record["product_id"]].add(bygene[record["gene_id"]])
    # HGNC-to-NCBI fallback joins a canonical node even if TSV omits the Entrez ID.
    validnodes = {g["node_id"] for g in genes}
    for g in old.execute("SELECT gene_id,hgnc_id,uniprot_ids_json FROM gene"):
        if g["hgnc_id"] in validnodes:
            bygene[g["gene_id"]] = g["hgnc_id"]
        if g["gene_id"] in bygene:
            for p in lst(g["uniprot_ids_json"]):
                byprotein["UniProtKB:" + p.removeprefix("UniProtKB:")].add(bygene[g["gene_id"]])

    def one(mapping, key):
        s = mapping.get(key, set())
        return next(iter(s)) if len(s) == 1 else None

    count = Counter()

    def claim(
        subject,
        predicate,
        obj,
        label="",
        polarity="positive",
        rank_value=0,
        resource="",
        locator="",
        refs=None,
        context=None,
        details=None,
    ):
        payload = (subject, predicate, obj, polarity, resource, locator, j(details or {}))
        cid = "CL:" + hashlib.sha256(j(payload).encode()).hexdigest()[:32]
        context = context or {"taxon": "NCBITaxon:9606", "cell_line": "unspecified"}
        context["taxon"] = str(context.get("taxon", "unknown")).replace("taxon:", "NCBITaxon:")
        pid = (
            "PROP:"
            + hashlib.sha256(j((subject, predicate, obj, polarity, context)).encode()).hexdigest()[:32]
        )
        db.execute(
            "INSERT OR IGNORE INTO claim VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                cid,
                subject,
                predicate,
                obj,
                label,
                polarity,
                rank_value,
                resource,
                locator,
                j(sorted(set(refs or []))),
                j(context),
                j(details or {}),
                pid,
            ),
        )
        count[resource] += 1
        return cid

    def document(nid, kind, text, resource, locator, meta=None):
        did = "DOC:" + hashlib.sha256(j((nid, kind, resource, locator)).encode()).hexdigest()[:32]
        db.execute(
            "INSERT OR REPLACE INTO document VALUES(?,?,?,?,?,?,?)",
            (did, nid, kind, text, resource, locator, j(meta or {})),
        )

    for g in genes:
        claim(
            g["node_id"],
            "has_identifier",
            g["node_id"],
            g.get("symbol", ""),
            resource="dataset_identifier_alignment",
            locator="datasets/genes.tsv#" + g["node_id"],
            details={"resolution_status": g.get("resolution_status"), "functional_evidence": False},
        )
    db.execute(
        "INSERT INTO source VALUES(?,?)",
        (
            "dataset_identifier_alignment",
            j({"path": "datasets/genes.tsv", "sha256": sha(ROOT / "datasets/genes.tsv"), "derived": True}),
        ),
    )
    terms = {r["term_id"]: dict(r) for r in old.execute("SELECT * FROM ontology_term WHERE ontology='GO'")}
    print("Copy GOA claims", flush=True)
    for r in old.execute("SELECT * FROM go_annotation"):
        nid = bygene.get(r["gene_id"])
        if not nid:
            continue
        refs = re.split(r"\|", r["reference"] or "")
        claim(
            nid,
            r["relation"],
            r["go_id"],
            terms.get(r["go_id"], {}).get("name", ""),
            r["polarity"],
            rank(r["evidence_code"]),
            r["source_resource_id"],
            r["locator"],
            [x for x in refs if x],
            {
                "taxon": r["taxon"],
                "cell_line": "unspecified",
                "annotation_extension": r["annotation_extension"],
            },
            dict(r),
        )
    db.commit()
    print("Copy UniProt context (not atomized or blindly projected)", flush=True)
    for r in old.execute("SELECT * FROM uniprot_record"):
        for nid in byprotein.get(r["product_id"], []):
            for field in ["function_text", "subcellular_location_text"]:
                if r[field]:
                    document(
                        nid, "uniprot_" + field, r[field], r["source_resource_id"], r["locator"], dict(r)
                    )
    paths = {
        r["pathway_id"]: dict(r)
        for r in old.execute("SELECT * FROM reactome_pathway WHERE species='Homo sapiens'")
    }
    children = defaultdict(set)
    for r in old.execute("SELECT * FROM reactome_relation"):
        if r["source_pathway_id"] in paths and r["target_pathway_id"] in paths:
            children[r["source_pathway_id"]].add(r["target_pathway_id"])
    disease = set()

    def descend(p):
        if p in disease:
            return
        disease.add(p)
        for c in children[p]:
            descend(c)

    for pid, p in paths.items():
        if p["name"] == "Disease":
            descend(pid)
    for pid, p in paths.items():
        p["disease_branch"] = pid in disease
        db.execute("INSERT INTO node VALUES(?,?,?,?,?)", (pid, "pathway", pid, p["name"], j(p)))
        claim(
            pid,
            "has_identifier",
            pid,
            p["name"],
            resource=p["source_resource_id"],
            locator=p["locator"],
            details={"functional_evidence": False},
        )
    for r in old.execute("SELECT * FROM reactome_summary"):
        if r["pathway_id"] in paths:
            document(
                r["pathway_id"], "reactome_summation", r["summary"], r["source_resource_id"], r["locator"]
            )
    for r in old.execute("SELECT * FROM reactome_pathway_go"):
        if r["pathway_id"] in paths:
            claim(
                r["pathway_id"],
                "has_process",
                r["go_id"],
                terms.get(r["go_id"], {}).get("name", ""),
                rank_value=2,
                resource=r["source_resource_id"],
                locator=r["locator"],
                details=dict(r),
            )
    for r in old.execute("SELECT * FROM reactome_membership"):
        nid = bygene.get(r["gene_id"])
        if nid and r["pathway_id"] in paths:
            cid = claim(
                nid,
                "member_of_pathway",
                r["pathway_id"],
                r["pathway_name"],
                rank_value=2,
                resource=r["source_resource_id"],
                locator=r["locator"],
                details=dict(r),
            )
            db.execute("INSERT INTO edge VALUES(?,?,?,?)", (nid, "member_of_pathway", r["pathway_id"], cid))
    for r in old.execute("SELECT * FROM reactome_relation"):
        if r["source_pathway_id"] in paths and r["target_pathway_id"] in paths:
            cid = claim(
                r["target_pathway_id"],
                "subpathway_of",
                r["source_pathway_id"],
                paths[r["source_pathway_id"]]["name"],
                rank_value=2,
                resource=r["source_resource_id"],
                locator=r["locator"],
                details=dict(r),
            )
            db.execute(
                "INSERT INTO edge VALUES(?,?,?,?)",
                (r["target_pathway_id"], "subpathway_of", r["source_pathway_id"], cid),
            )
    print("Import supplementary claims", flush=True)
    p = RAW / "supplementary/ncbi_gene2go.gz"
    if p.exists() and "ncbi_gene2go" in available:
        with gzip.open(p, "rt", encoding="utf-8") as f:
            for line_no, line in enumerate(f, 1):
                if not line.startswith("9606\t"):
                    continue
                a = line.rstrip("\n").split("\t")
                if len(a) < 8:
                    continue
                nid = bygene.get("NCBIGene:" + a[1])
                if not nid:
                    continue
                relation = {"Function": "enables", "Process": "involved_in", "Component": "located_in"}.get(
                    a[7], "associated_with"
                )
                # Keep explicit relation qualifiers instead of coercing contributes_to / colocalizes_with.
                quals = [x for x in a[4].split("|") if x not in ["", "-", "NOT"]]
                if quals:
                    relation = quals[0]
                claim(
                    nid,
                    relation,
                    a[2],
                    a[5],
                    polarity="negative" if "NOT" in a[4].split("|") else "positive",
                    rank_value=rank(a[3]),
                    resource="ncbi_gene2go",
                    locator="line:" + str(line_no),
                    refs=["PMID:" + x for x in a[6].split("|") if x.isdigit()],
                    details={
                        "raw_fields": a,
                        "evidence_code": a[3],
                        "evidence_dependence": "May duplicate GOA assertions; aggregation uses max, not source counts.",
                    },
                )
    p = RAW / "supplementary/hpa_subcellular.zip"
    if p.exists():
        with zipfile.ZipFile(p) as z:
            f = io.StringIO(z.read("subcellular_location.tsv").decode("utf-8"))
            for i, r in enumerate(csv.DictReader(f, delimiter="\t"), 2):
                nid = one(byens, r["Gene"])
                if not nid:
                    continue
                for label, go in re.findall(r"([^;]+?) \((GO:\d+)\)", r.get("GO id", "")):
                    reliability = next(
                        (
                            s
                            for s in ["Enhanced", "Supported", "Approved", "Uncertain"]
                            if label in r.get(s, "").split(";")
                        ),
                        r["Reliability"],
                    )
                    claim(
                        nid,
                        "located_in",
                        go,
                        label,
                        rank_value=3
                        if reliability in ["Enhanced", "Supported"]
                        else 2
                        if reliability == "Approved"
                        else 1,
                        resource="hpa_subcellular",
                        locator="subcellular_location.tsv:line:" + str(i),
                        details={**r, "location_reliability": reliability},
                        context={
                            "taxon": "NCBITaxon:9606",
                            "cell_line": "HPA assayed lines; not assumed K562/RPE1/hESC",
                        },
                    )
    p = RAW / "supplementary/trrust_human.tsv"
    if p.exists():
        with p.open(encoding="utf-8") as f:
            for i, line in enumerate(f, 1):
                a = line.rstrip().split("\t")
                if len(a) < 4:
                    continue
                src = one(bysym, a[0])
                tar = one(bysym, a[1])
                if not src:
                    continue
                refs = ["PMID:" + x for x in a[3].split(";") if x.isdigit()]
                cid = claim(
                    src,
                    "regulates_expression_of",
                    tar or "SYMBOL:" + a[1],
                    a[1],
                    rank_value=2,
                    resource="trrust_human",
                    locator="line:" + str(i),
                    refs=refs,
                    details={
                        "effect": a[2],
                        "raw_fields": a,
                        "rank_note": "curated relationship; assay strength not independently verified",
                    },
                )
                db.execute(
                    "INSERT INTO edge VALUES(?,?,?,?)",
                    (src, "regulates_expression_of", tar or "SYMBOL:" + a[1], cid),
                )
                go = {"Activation": "GO:0010628", "Repression": "GO:0010629"}.get(a[2], "GO:0010468")
                claim(
                    src,
                    "involved_in",
                    go,
                    terms.get(go, {}).get("name", ""),
                    rank_value=2,
                    resource="trrust_human",
                    locator="line:" + str(i),
                    refs=refs,
                    details={
                        "derived_from_claim_id": cid,
                        "rule": "expression_regulation_effect_to_GO_v1",
                        "effect": a[2],
                        "not_DNA_binding_TF_qualification": True,
                    },
                )
    p = RAW / "supplementary/complexportal_human.tsv"
    if p.exists():
        ontology, _ = read_obo(RAW / "reference/go/2026-06-19/go-basic.obo")
        from functools import lru_cache

        @lru_cache(None)
        def is_complex(go):
            return go == "GO:0032991" or any(
                is_complex(par) for par, rel in ontology.get(go, {}).get("parents", []) if rel == "is_a"
            )

        for i, r in enumerate(rows(p), 2):
            if r["Taxonomy identifier"] != "9606":
                continue
            refs = ["PMID:" + x for x in re.findall(r"pubmed:(\d+)", r["Cross references"])]
            predicted = any(
                s in r["Evidence Code"].lower()
                for s in ["predic", "computational", "eco:0000250", "eco:0000255"]
            )
            evidence_rank = 1 if predicted else 2
            for protein in r["Identifiers (and stoichiometry) of molecules in complex"].split("|"):
                protein = protein.split("(")[0].split("-")[0]
                for nid in byprotein.get("UniProtKB:" + protein, []):
                    claim(
                        nid,
                        "part_of_complex",
                        r["#Complex ac"],
                        r["Recommended name"],
                        rank_value=evidence_rank,
                        resource="complexportal_human",
                        locator="line:" + str(i),
                        refs=refs,
                        details=r,
                    )
                    # Never inherit a complex's BP/MF onto its members.
                    for go in re.findall(r"GO:\d+", r["Go Annotations"]):
                        if terms.get(go, {}).get("namespace") == "cellular_component" and is_complex(go):
                            claim(
                                nid,
                                "part_of",
                                go,
                                terms[go]["name"],
                                rank_value=evidence_rank,
                                resource="complexportal_human",
                                locator="line:" + str(i),
                                refs=refs,
                                details={
                                    "complex_id": r["#Complex ac"],
                                    "rule": "curated_complex_CC_membership_only",
                                    "evidence_code": r["Evidence Code"],
                                },
                            )
    p = RAW / "supplementary/signor.tsv"
    if p.exists():
        for i, r in enumerate(rows(p), 2):
            if r["TYPEA"] != "protein":
                continue
            nid = one(byprotein, "UniProtKB:" + r["IDA"])
            if not nid:
                continue
            tar = one(byprotein, "UniProtKB:" + r["IDB"]) if r["TYPEB"] == "protein" else None
            cid = claim(
                nid,
                "causally_regulates",
                tar or r["DATABASEB"] + ":" + r["IDB"],
                r["ENTITYB"],
                rank_value=2,
                resource="signor",
                locator="line:" + str(i),
                refs=["PMID:" + x for x in re.findall(r"\d+", r["PMID"])],
                context={
                    "taxon": r["TAX_ID"],
                    "cell_line": r["CELL_DATA"],
                    "tissue": r["TISSUE_DATA"],
                    "species_scope": "human-mapped entities; experiment taxon retained",
                },
                details=r,
            )
            db.execute(
                "INSERT INTO edge VALUES(?,?,?,?)",
                (nid, "causally_regulates", tar or r["DATABASEB"] + ":" + r["IDB"], cid),
            )
    db.execute(
        "INSERT INTO metadata VALUES(?,?)",
        (
            "build_policy",
            j(
                {
                    "version": "trace-claims-v2.0",
                    "rank": "ordinal, not probabilities",
                    "negative_GO_propagation": "exact only",
                    "uniprot_prose": "context document, not automatically converted to atomic claims",
                    "time": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                }
            ),
        ),
    )
    db.commit()
    report = {
        "nodes": dict(db.execute("SELECT node_type,count(*) FROM node GROUP BY node_type")),
        "claims": db.execute("SELECT count(*) FROM claim").fetchone()[0],
        "documents": db.execute("SELECT count(*) FROM document").fetchone()[0],
        "claims_by_source": dict(db.execute("SELECT resource_id,count(*) FROM claim GROUP BY resource_id")),
        "sources": len(receipts),
        "human_pathways": len(paths),
        "disease_branch_pathways": len(disease),
        "go_ontology_version": next(
            (
                line.strip()
                for line in (RAW / "reference/go/2026-06-19/go-basic.obo").open(encoding="utf-8")
                if line.startswith("data-version:")
            ),
            None,
        ),
    }
    (OUT / "claim_build_report.json").write_text(json.dumps(report, indent=2) + "\n")
    db.row_factory = sqlite3.Row
    with (OUT / "graph_edges.tsv").open("w", newline="", encoding="utf8") as stream:
        writer = csv.writer(stream, delimiter="\t")
        writer.writerow(["source", "predicate", "target", "claim_id"])
        writer.writerows(
            db.execute(
                "SELECT DISTINCT e.source,e.predicate,e.target,e.claim_id FROM edge e JOIN node s ON e.source=s.node_id JOIN node t ON e.target=t.node_id ORDER BY e.source,e.predicate,e.target,e.claim_id"
            )
        )
    old.close()
    db.close()


def read_obo(path):
    terms = {}
    current = None
    version = ""
    for line in path.open(encoding="utf-8"):
        line = line.rstrip("\n")
        if line.startswith("data-version:"):
            version = line.split(": ", 1)[1]
        if line == "[Term]":
            current = {"parents": [], "alt_ids": [], "obsolete": False, "subsets": []}
            continue
        if line.startswith("["):
            current = None
        if current is None or ": " not in line:
            continue
        k, v = line.split(": ", 1)
        if k == "id":
            current["id"] = v
            terms[v] = current
        elif k in ["name", "namespace", "def"]:
            current[k] = v
        elif k == "is_a":
            current["parents"].append((v.split()[0], "is_a"))
        elif k == "relationship" and v.startswith("part_of "):
            current["parents"].append((v.split()[1], "part_of"))
        elif k == "is_obsolete":
            current["obsolete"] = v == "true"
        elif k == "alt_id":
            current["alt_ids"].append(v)
        elif k == "subset":
            current["subsets"].append(v)
    return terms, version


def review_files(root):
    root = Path(root)
    return [
        root / "literature/astra_medium_results.jsonl",
        root / "literature/pathways/results.jsonl",
        *sorted((root / "literature/review_batches").glob("*.jsonl")),
    ]


def hid(prefix, x):
    return prefix + hashlib.sha256(j(x).encode()).hexdigest()[:32]


def add_literature(OUT):
    files = review_files(ROOT)
    db = sqlite3.connect(OUT / "trace.sqlite3")
    db.row_factory = sqlite3.Row
    nodes = {r["node_id"]: r["node_type"] for r in db.execute("SELECT node_id,node_type FROM node")}
    terms, _ = read_obo(ROOT / "raw/reference/go/2026-06-19/go-basic.obo")
    audit_file = ROOT / "audit/literature_publication_audit.json"
    publication_audit = (
        {r["reference"]: r for r in json.loads(audit_file.read_text(encoding="utf-8"))["references"]}
        if audit_file.exists()
        else {}
    )
    report = {
        "mode": "import",
        "accepted": [],
        "excluded": [],
        "policy": "Only LLM source-reviewed accepted candidates. Search matches alone are never claims. GO mappings remain explicit LLM interpretations.",
    }
    for path in files:
        if not path.exists():
            continue
        for i, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
            if not line.strip():
                continue
            r = json.loads(line)
            reason = None
            if r.get("review_status") not in ["accepted_candidate", "accepted"]:
                reason = "not_accepted_by_literature_reviewer"
            elif r.get("node_id") not in nodes:
                reason = "unknown_node_after_identity_alignment"
            elif r["node_id"].startswith("UNRESOLVED:"):
                reason = "unresolved_identity"
            elif not r.get("source_url"):
                reason = "missing_source_url"
            elif not (r.get("pmid") or r.get("doi")):
                reason = "missing_publication_identifier"
            elif not r.get("paraphrased_claim"):
                reason = "missing_source_supported_statement"
            elif r.get("object_id", "").startswith("GO:") and (
                r["object_id"] not in terms or terms[r["object_id"]]["obsolete"]
            ):
                reason = "invalid_or_obsolete_GO"
            elif r.get("reviewer_model", "gpt-6-astra") != "gpt-6-astra":
                reason = "unexpected_reviewer_model"
            if reason:
                report["excluded"].append(
                    {
                        "node_id": r.get("node_id"),
                        "path": str(path.relative_to(ROOT)),
                        "line": i,
                        "reason": reason,
                    }
                )
                continue
            if (
                nodes[r["node_id"]] == "pathway"
                and r["object_id"].startswith("GO:")
                and (
                    terms[r["object_id"]]["namespace"] != "biological_process"
                    or r["predicate"] != "has_process"
                )
            ):
                report["excluded"].append(
                    {"node_id": r["node_id"], "line": i, "reason": "pathway_type_contract"}
                )
                continue
            refs = []
            if r.get("pmid"):
                refs.append("PMID:" + str(r["pmid"]))
            if r.get("doi"):
                refs.append("DOI:" + r["doi"])
            resource = "literature:" + refs[0]
            publication_status = publication_audit.get(refs[0], {"status": "not_screened"})
            if publication_status["status"] != "resolved":
                report["excluded"].append(
                    {
                        "node_id": r["node_id"],
                        "path": str(path.relative_to(ROOT)),
                        "line": i,
                        "reason": "publication_" + publication_status["status"],
                    }
                )
                continue
            normalize_doi = (
                lambda s: str(s or "").lower().removeprefix("https://doi.org/").removeprefix("doi:").strip()
            )
            if (
                r.get("doi")
                and publication_status.get("doi")
                and normalize_doi(r["doi"]) != normalize_doi(publication_status["doi"])
            ):
                report["excluded"].append(
                    {
                        "node_id": r["node_id"],
                        "path": str(path.relative_to(ROOT)),
                        "line": i,
                        "reason": "publication_DOI_mismatch",
                    }
                )
                continue
            locator = str(path.relative_to(ROOT)).replace("\\", "/") + ":line:" + str(i)
            context = r.get("context") or {"taxon": "unspecified", "cell_line": "unspecified"}
            rank = int(r.get("evidence_rank", 2))
            if r["object_id"].startswith("GO:"):
                rank = min(rank, 2)  # Ontology mapping is an interpretation.
            if publication_status.get("preprint"):
                rank = min(rank, 2)
            details = {
                **r,
                "extractor_model": "gpt-6-astra",
                "extractor_reasoning_effort": "medium",
                "import_validation": "node identity, source identifiers, reviewer acceptance, ontology and type contract; not independent expert peer review",
                "input_record_sha256": hashlib.sha256(line.encode()).hexdigest(),
            }
            details["publication_metadata_audit"] = publication_status
            cid = hid(
                "CL:",
                (
                    r["node_id"],
                    r["predicate"],
                    r["object_id"],
                    r.get("polarity", "positive"),
                    resource,
                    locator,
                    j(details),
                ),
            )
            pid = hid(
                "PROP:",
                (r["node_id"], r["predicate"], r["object_id"], r.get("polarity", "positive"), context),
            )
            report["accepted"].append(
                {
                    "claim_id": cid,
                    "node_id": r["node_id"],
                    "object_id": r["object_id"],
                    "source": resource,
                    "path": str(path.relative_to(ROOT)),
                    "line": i,
                }
            )
            meta = {
                "resource_id": resource,
                "url": r["source_url"],
                "references": refs,
                "publication_date": r.get("publication_date"),
                "retrieved_at": r.get("retrieval_date"),
                "extraction_record": locator,
                "acquisition_method": r.get("source_access", "see reviewer search log"),
                "extractor_model": "gpt-6-astra",
                "reasoning_effort": "medium",
            }
            db.execute("INSERT OR IGNORE INTO source VALUES(?,?)", (resource, j(meta)))
            db.execute(
                "INSERT OR IGNORE INTO claim VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    cid,
                    r["node_id"],
                    r["predicate"],
                    r["object_id"],
                    r.get("object_label", ""),
                    r.get("polarity", "positive"),
                    rank,
                    resource,
                    locator,
                    j(refs),
                    j(context),
                    j(details),
                    pid,
                ),
            )
            did = hid("DOC:", (r["node_id"], resource, "Astra interpreted claim", r["paraphrased_claim"]))
            db.execute(
                "INSERT OR IGNORE INTO document VALUES(?,?,?,?,?,?,?)",
                (
                    did,
                    r["node_id"],
                    "astra_source_review",
                    r["paraphrased_claim"] + " Limitations: " + r.get("limitations", ""),
                    resource,
                    locator,
                    j(details),
                ),
            )
    report["accepted_claims"] = len(report["accepted"])
    report["accepted_nodes"] = len({r["node_id"] for r in report["accepted"]})
    report["excluded_rows"] = len(report["excluded"])
    (OUT / "literature_import_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    with db:
        db.execute(
            "INSERT OR REPLACE INTO metadata VALUES(?,?)",
            (
                "literature_import_policy",
                j(
                    {
                        "extractor": "gpt-6-astra",
                        "reasoning": "medium",
                        "search_hits_are_evidence": False,
                        "accepted_rows": report["accepted_claims"],
                    }
                ),
            ),
        )
        db.commit()
        with gzip.open(OUT / "atomic_claims.jsonl.gz", "wt", encoding="utf-8") as f:
            for row in db.execute("SELECT * FROM claim ORDER BY subject,claim_id"):
                d = dict(row)
                for key in ["references_json", "context_json", "details_json"]:
                    d[key.removesuffix("_json")] = json.loads(d.pop(key))
                f.write(j(d) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k not in ["accepted", "excluded"]}, indent=2))
    db.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT.parents[1] / "artifacts/claims")
    args = parser.parse_args()
    build(args.out)
    add_literature(args.out)

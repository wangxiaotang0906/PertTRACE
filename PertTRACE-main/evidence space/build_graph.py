# -*- coding: utf-8 -*-
"""Compile a closed-world, typed initial graph from frozen knowledge only."""
from pathlib import Path
from collections import Counter, defaultdict
import argparse, csv, datetime, gzip, json, re, sqlite3, sys
import numpy as np
from identities import (
    ROOT,
    TRACE,
    TENSOR,
    CLAIMS,
    RAW,
    RELATIONS,
    Identities,
    js,
    key,
    sha,
    rows,
    dump,
    readonly,
    edge_identity,
    signor_relation,
)

SCHEMA = """
PRAGMA journal_mode=MEMORY;
PRAGMA synchronous=OFF;
PRAGMA cache_size=-1048576;
PRAGMA temp_store=MEMORY;
CREATE TABLE node(row_index INTEGER PRIMARY KEY,node_id TEXT UNIQUE,node_type TEXT,symbol TEXT,name TEXT,metadata_json TEXT);
CREATE TABLE source(resource_id TEXT PRIMARY KEY,metadata_json TEXT);
CREATE TABLE edge(edge_id TEXT PRIMARY KEY,pair_id TEXT,source_id TEXT,predicate TEXT,target_id TEXT,source_index INTEGER,target_index INTEGER,directed INTEGER,edge_group TEXT);
CREATE UNIQUE INDEX edge_triple ON edge(source_id,predicate,target_id);
CREATE TABLE claim(relation_claim_id TEXT PRIMARY KEY,edge_id TEXT,origin_claim_id TEXT,resource_id TEXT,locator TEXT,stance TEXT,biological_sign TEXT,source_variable TEXT,target_variable TEXT,evidence_tier TEXT,admission_status TEXT,benchmark_excluded INTEGER,references_json TEXT,evidence_groups_json TEXT,context_json TEXT,details_json TEXT);
CREATE INDEX claim_edge ON claim(edge_id);
CREATE INDEX claim_source ON claim(resource_id);
CREATE TABLE metadata(key TEXT PRIMARY KEY,value TEXT);
"""


def build(output, include_external=True):
    output.mkdir(parents=True, exist_ok=False)
    out = output / "graph"
    out.mkdir(parents=True, exist_ok=True)
    studies = output / "edge evidence" / "studies"
    studies.mkdir(parents=True)
    audit = output / "audit"
    audit.mkdir(exist_ok=True)
    ids = Identities()
    path = studies / "edge_knowledge.sqlite3"
    db = sqlite3.connect(path)
    db.executescript(SCHEMA)
    for nid, n in ids.nodes.items():
        meta = ids.genes.get(nid, {})
        db.execute(
            "INSERT INTO node VALUES(?,?,?,?,?,?)",
            (int(n["row_index"]), nid, n["node_type"], n["symbol"], n["name"], js(meta)),
        )
    policy = json.loads((TENSOR / "benchmark_source_policy.json").read_text(encoding="utf8"))
    excluded_pmids = {r["pmid"] for r in policy["direct_references"]}
    excluded_dois = {r["doi"].lower() for r in policy["direct_references"]}
    source_receipts = []
    mapping_cache = {}
    mapping_counts = Counter()
    rejected = Counter()
    counts = Counter()
    ef = gzip.open(audit / "excluded_source_rows.jsonl.gz", "wt", encoding="utf8")
    mf = (audit / "identity_mapping.tsv").open("w", encoding="utf8", newline="")
    mw = csv.writer(mf, delimiter="\t")
    mw.writerow(
        ["resource_id", "namespace", "source_identifier", "node_id", "mapping_status", "candidate_node_ids"]
    )

    def resolve(resource, s, namespace="symbol"):
        ck = (resource, namespace, str(s))
        if ck not in mapping_cache:
            nid, status, candidate = ids.resolve(s, namespace)
            mapping_cache[ck] = nid
            mapping_counts[(resource, status)] += 1
            mw.writerow([resource, namespace, s, nid or "", status, js(candidate)])
        return mapping_cache[ck]

    def exclude(resource, locator, reason, details):
        rejected[(resource, reason)] += 1
        ef.write(js(dict(resource_id=resource, locator=locator, reason=reason, details=details)) + "\n")

    def source(resource, meta):
        db.execute("INSERT OR REPLACE INTO source VALUES(?,?)", (resource, js(meta)))
        source_receipts.append({"resource_id": resource, **meta})

    def add(
        src,
        rel,
        tar,
        origin,
        resource,
        locator,
        sign="unknown",
        tier="curated",
        refs=None,
        context=None,
        details=None,
        admission="accepted",
    ):
        if src not in ids.nodes or tar not in ids.nodes:
            exclude(
                resource,
                locator,
                "endpoint_outside_TRACE",
                dict(source_id=src, target_id=tar, origin_claim_id=origin),
            )
            return
        # True curated autoregulation is biological. STRING/motif self edges
        # are excluded separately and model-added self loops are never counted.
        eid, s, t, pair = edge_identity(src, rel, tar)
        registry = RELATIONS[rel]
        db.execute(
            "INSERT OR IGNORE INTO edge VALUES(?,?,?,?,?,?,?,?,?)",
            (
                eid,
                pair,
                s,
                rel,
                t,
                int(ids.nodes[s]["row_index"]),
                int(ids.nodes[t]["row_index"]),
                int(registry["directed"]),
                registry["group"],
            ),
        )
        refs = sorted(set(refs or []))
        context = context or {}
        details = details or {}
        blocked = any(
            str(x).removeprefix("PMID:") in excluded_pmids
            or str(x).lower().removeprefix("doi:") in excluded_dois
            for x in refs
        )
        if blocked:
            admission = "excluded_benchmark_source"
        groups = sorted(
            set("PMID:" + str(x).removeprefix("PMID:") for x in refs if str(x).startswith("PMID:"))
        )
        if not groups:
            groups = [resource + ":" + locator]
        cid = key("ECL:", (eid, resource, origin, locator, sign, context))
        values = (
            cid,
            eid,
            origin,
            resource,
            locator,
            "supports",
            sign,
            registry["source_variable"],
            registry["target_variable"],
            tier,
            admission,
            int(blocked),
            js(refs),
            js(groups),
            js(context),
            js(details),
        )
        db.execute("INSERT OR IGNORE INTO claim VALUES(" + ",".join("?" for _ in values) + ")", values)
        counts[resource] += 1

    trace = readonly(CLAIMS / "trace.sqlite3")
    sources = {
        r["resource_id"]: json.loads(r["metadata_json"]) for r in trace.execute("SELECT * FROM source")
    }
    used = set()
    query = "SELECT c.* FROM edge e JOIN claim c ON c.claim_id=e.claim_id"
    for r in trace.execute(query):
        details = json.loads(r["details_json"])
        rel = r["predicate"]
        resource = r["resource_id"]
        used.add(resource)
        refs = json.loads(r["references_json"])
        tier = "curated"
        if resource == "signor":
            rel, sign = signor_relation(details)
            # Do not reuse TRACE's legacy digit-only parser: PMC/Books IDs
            # must not be fabricated into different PubMed identifiers.
            refs = []
            for value in re.split(r"[;,|\s]+", details.get("PMID", "").strip()):
                if value.isdigit():
                    refs.append("PMID:" + value)
                elif re.fullmatch(r"PMC\d+", value):
                    refs.append("PMCID:" + value)
                elif re.fullmatch(r"NBK\d+", value):
                    refs.append("NCBIBooks:" + value)
                elif value:
                    refs.append("source_reference:" + value)
        elif resource == "trrust_human":
            sign = {"Activation": "positive", "Repression": "negative", "Unknown": "unknown"}.get(
                details.get("effect"), "unknown"
            )
        else:
            sign = "not_applicable"
        if rel == "member_of_pathway" and details.get("evidence_code") == "IEA":
            tier = "computational"
        add(
            r["subject"],
            rel,
            r["object_id"],
            r["claim_id"],
            resource,
            r["locator"],
            sign=sign,
            tier=tier,
            refs=refs,
            context=json.loads(r["context_json"]),
            details=details,
        )
    for resource in sorted(used):
        source(
            resource,
            {
                "origin": "evidence space/node evidence/claims/trace.sqlite3",
                "original_source": sources[resource],
            },
        )
    db.commit()
    print("Imported TRACE", dict(counts), flush=True)
    if include_external:
        tf_path = RAW / "humantfs/qualified_tf_nodes.tsv"
        qualified_tfs = {r["node_id"] for r in rows(tf_path)}
        source(
            "lambert_humantfs_v1_01",
            {
                "path": str(tf_path.relative_to(ROOT)).replace("\\", "/"),
                "sha256": sha(tf_path),
                "role": "CellOracle source TF qualification, not target-edge proof",
            },
        )
        for kind in ["txpert", "celloracle"]:
            p = RAW / kind / "normalized_source_edges.tsv.gz"
            if not p.exists():
                raise FileNotFoundError(str(p))
            resource = "txpert_string_v11_5" if kind == "txpert" else "celloracle_hg38_promoter_fpr2"
            source(
                resource,
                {
                    "path": str(p.relative_to(ROOT)).replace("\\", "/"),
                    "sha256": sha(p),
                    "bytes": p.stat().st_size,
                    "manifest_directory": (RAW / kind).relative_to(ROOT).as_posix(),
                    "type": "computational_prior",
                },
            )
            with gzip.open(p, "rt", encoding="utf8", newline="") as f:
                for i, r in enumerate(csv.DictReader(f, delimiter="\t"), 2):
                    srcid = r["source_identifier"]
                    tarid = r["target_identifier"]
                    loc = r.get("source_locator") or "normalized:line:" + str(i)
                    src = resolve(resource, srcid, r.get("source_namespace") or "symbol")
                    tar = resolve(resource, tarid, r.get("target_namespace") or "symbol")
                    if not src or not tar:
                        exclude(resource, loc, "unmapped_or_ambiguous_endpoint", r)
                        continue
                    if src == tar:
                        exclude(resource, loc, "self_prior_excluded", r)
                        continue
                    if kind == "celloracle" and src not in qualified_tfs:
                        exclude(
                            resource,
                            loc,
                            "TF_qualification_not_established_in_frozen_catalogue",
                            {
                                "source_id": src,
                                "target_id": tar,
                                "source_identifier": srcid,
                                "target_identifier": tarid,
                            },
                        )
                        continue
                    if kind == "txpert" and float(r.get("source_score") or 0) < 700:
                        exclude(resource, loc, "below_frozen_STRING_700_threshold", r)
                        continue
                    rel = (
                        "functional_association" if kind == "txpert" else "candidate_regulates_expression_of"
                    )
                    details = json.loads(r.get("details_json") or "{}")
                    details.update(
                        {
                            "source_identifier": srcid,
                            "target_identifier": tarid,
                            "source_score": r.get("source_score"),
                            "score_is_probability_of_regulation": False,
                        }
                    )
                    add(
                        src,
                        rel,
                        tar,
                        key("SRCROW:", (resource, loc, srcid, tarid)),
                        resource,
                        loc,
                        sign="not_applicable" if kind == "txpert" else "unknown",
                        tier="computational",
                        context={
                            "taxon": "NCBITaxon:9606",
                            "cell_line": "unspecified",
                            "state": "unspecified",
                            "assembly": "GRCh38" if kind == "celloracle" else "protein network",
                        },
                        details=details,
                        admission="accepted_prior",
                    )
                    if i % 50000 == 0:
                        db.commit()
                        print(kind, i, flush=True)
            db.commit()
            print("Imported", kind, counts[resource], flush=True)
    trace.close()
    mf.close()
    ef.close()
    dump(
        audit / "mapping_summary.json",
        {
            "identifier_mappings": [
                dict(resource_id=r, status=s, count=n) for (r, s), n in sorted(mapping_counts.items())
            ],
            "excluded_rows": [
                dict(resource_id=r, reason=s, count=n) for (r, s), n in sorted(rejected.items())
            ],
        },
    )
    dump(output / "design/relation_registry.json", RELATIONS)
    dump(output / "raw/source_manifest.json", source_receipts)
    input_hashes = {
        str(p.relative_to(ROOT)).replace("\\", "/"): sha(p)
        for p in [
            TRACE / "datasets/genes.tsv",
            TENSOR / "node_index.tsv",
            CLAIMS / "graph_edges.tsv",
            TRACE / "raw/reference/hgnc/2026-08-20/hgnc_complete_set.txt",
            TENSOR / "benchmark_source_policy.json",
        ]
    }
    db.execute("INSERT INTO metadata VALUES(?,?)", ("input_hashes", js(input_hashes)))
    db.execute(
        "INSERT INTO metadata VALUES(?,?)",
        (
            "policy",
            js(
                {
                    "version": "edge-graph-1.0",
                    "string_threshold": 700,
                    "node_universe": "exact TRACE node_index",
                    "celloracle": "promoter motif candidate layer",
                    "go_similarity": "retained raw, excluded from primary graph to avoid conflating coannotation with relation evidence",
                    "self_loops": "curated self-regulation retained; computational prior self loops excluded",
                    "benchmark_source_policy": policy,
                }
            ),
        ),
    )
    db.commit()
    cur = db.execute("SELECT * FROM edge ORDER BY source_index,predicate,target_index")
    columns = [d[0] for d in cur.description]
    allrows = cur.fetchall()
    with gzip.open(out / "edges.tsv.gz", "wt", encoding="utf8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["edge_index"] + columns)
        for i, r in enumerate(allrows):
            w.writerow([i] + list(r))
    with (out / "nodes.tsv").open("w", encoding="utf8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["row_index", "node_id", "node_type", "symbol", "name"])
        for n in ids.nodes.values():
            w.writerow([n[k] for k in ["row_index", "node_id", "node_type", "symbol", "name"]])
    names = sorted(RELATIONS)
    relindex = {r: i for i, r in enumerate(names)}
    source_index = np.array([r[5] for r in allrows], dtype=np.int64)
    target_index = np.array([r[6] for r in allrows], dtype=np.int64)
    np.savez_compressed(
        out / "edge_index.npz",
        edge_index=np.stack([source_index, target_index]),
        relation_type=np.array([relindex[r[3]] for r in allrows], dtype=np.int16),
        directed=np.array([r[7] for r in allrows], dtype=bool),
    )
    dump(out / "relation_index.json", names)
    byrel = dict(db.execute("SELECT predicate,count(*) FROM edge GROUP BY predicate"))
    active = set(source_index) | set(target_index)
    ordered = {(r[2], r[4]) for r in allrows}
    unordered = {tuple(sorted((r[2], r[4]))) for r in allrows}
    stats = {
        "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "node_count": len(ids.nodes),
        "gene_nodes": len(ids.genes),
        "pathway_nodes": len(ids.nodes) - len(ids.genes),
        "unique_typed_edges": len(allrows),
        "ordered_endpoint_pairs": len(ordered),
        "unordered_endpoint_pairs": len(unordered),
        "edge_counts_by_relation": byrel,
        "edge_counts_by_group": dict(db.execute("SELECT edge_group,count(*) FROM edge GROUP BY edge_group")),
        "source_assertions": db.execute("SELECT count(*) FROM claim").fetchone()[0],
        "claims_by_resource": dict(db.execute("SELECT resource_id,count(*) FROM claim GROUP BY resource_id")),
        "active_nodes": len(active),
        "isolated_nodes": len(ids.nodes) - len(active),
        "endpoint_violations": db.execute(
            "SELECT count(*) FROM edge e LEFT JOIN node s ON s.node_id=e.source_id LEFT JOIN node t ON t.node_id=e.target_id WHERE s.node_id IS NULL OR t.node_id IS NULL"
        ).fetchone()[0],
        "input_hashes": input_hashes,
        "include_external_sources": include_external,
        "counts_exclude_reverse_message_edges_and_model_self_loops": True,
        "benchmark_excluded_claims": db.execute(
            "SELECT count(*) FROM claim WHERE benchmark_excluded=1"
        ).fetchone()[0],
    }
    dump(audit / "graph_summary.json", stats)
    db.close()
    print(json.dumps(stats, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "artifacts/prior_graph")
    parser.add_argument("--trace-only", action="store_true")
    args = parser.parse_args()
    build(args.out, not args.trace_only)

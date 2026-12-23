"""Build node features and edge evidence from frozen sources.

compile-nodes encodes the atomic claim ledger. extract-edges processes local
titles and abstracts. compile-edges maps evidence to a dataset panel.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import sqlite3
import re
import tempfile
from contextlib import closing, ExitStack
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TENSOR = HERE / "node evidence" / "Compiled Tensor"
CHANNELS = ("direct_support", "direct_refutation", "qualified_support", "qualified_refutation", "evaluated")
FACETS = {"biological_process": "BP", "molecular_function": "MF", "cellular_component": "CC"}
DIRECT = {
    "BP": {"involved_in", "has_process"},
    "MF": {"enables"},
    "CC": {"located_in", "part_of", "is_active_in"},
}
QUALIFIED = {
    "BP": {
        "acts_upstream_of",
        "acts_upstream_of_or_within",
        "acts_upstream_of_negative_effect",
        "acts_upstream_of_positive_effect",
        "acts_upstream_of_or_within_negative_effect",
        "acts_upstream_of_or_within_positive_effect",
    },
    "MF": {"contributes_to"},
    "CC": {"colocalizes_with"},
}
RELATIONS = {
    "gg": "functional_association",
    "tg": "candidate_regulates_expression_of",
    "gp": "member_of_pathway",
    "pp": "subpathway_of",
}
EDGE_COLUMNS = [
    "src",
    "dst",
    "reverse_of_card",
    "edge_id",
    "predicate",
    "n_support",
    "n_contradict",
    "evidence_score",
    "evidence_claim_ids",
]


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def open_text(path):
    path = Path(path)
    return (
        gzip.open(path, "rt", encoding="utf-8-sig")
        if path.suffix == ".gz"
        else path.open(encoding="utf-8-sig")
    )


def json_records(path):
    with open_text(path) as stream:
        for number, line in enumerate(stream, 1):
            if line.strip():
                record = json.loads(line)
                if not isinstance(record, dict):
                    raise ValueError(f"Expected JSON object at {path}:{number}")
                yield record


def readonly_db(path):
    connection = sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA query_only=ON")
    return connection


def fingerprint(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return {
        "path": path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else path.name,
        "bytes": Path(path).stat().st_size,
        "sha256": digest.hexdigest(),
    }


def source_path(explicit, default):
    path = Path(explicit) if explicit else default
    if not path.is_file():
        raise FileNotFoundError(f"Required frozen input is missing: {path}")
    return path.resolve()


def prepare_output(args, sources):
    output = args.out.resolve()
    if any(p.resolve() == output or p.resolve().is_relative_to(output) for p in sources):
        raise ValueError("Output must not contain an input file.")
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError(f"Choose a new or empty output directory: {output}")
    output.mkdir(parents=True, exist_ok=True)
    return output


def index_table(path, index_column, identity_column):
    frame = pd.read_csv(path, sep="\t", keep_default_na=False)
    if not np.array_equal(frame[index_column].to_numpy(), np.arange(len(frame))):
        raise ValueError(f"{path}: {index_column} must be contiguous and in file order")
    if frame[identity_column].duplicated().any():
        raise ValueError(f"{path}: duplicate {identity_column}")
    return frame


def ontology(path):
    """Read only is_a/part_of parents; regulatory GO relations never project."""
    terms, term, version = {}, None, "unknown"
    with open_text(path) as stream:
        for line in stream:
            line = line.strip()
            if line.startswith("data-version:"):
                version = line.split(":", 1)[1].strip()
            if line == "[Term]":
                term = {"parents": [], "alt_ids": [], "obsolete": False}
                continue
            if line.startswith("["):
                term = None
            if term is None or ": " not in line:
                continue
            key, value = line.split(": ", 1)
            if key == "id":
                term["id"] = value
                terms[value] = term
            elif key in ("name", "namespace"):
                term[key] = value
            elif key == "is_a":
                term["parents"].append(value.split()[0])
            elif key == "relationship" and value.startswith("part_of "):
                term["parents"].append(value.split()[1])
            elif key == "alt_id":
                term["alt_ids"].append(value)
            elif key == "is_obsolete":
                term["obsolete"] = value == "true"
    aliases = {alternate: go for go, item in terms.items() for alternate in item["alt_ids"]}

    @lru_cache(None)
    def ancestors(go):
        if go not in terms or terms[go]["obsolete"]:
            return frozenset()
        result = {go}
        for parent in terms[go]["parents"]:
            result.update(ancestors(parent))
        return frozenset(result)

    return terms, aliases, ancestors, version


def ledger_claims(path):
    if path.suffix in (".sqlite3", ".sqlite", ".db"):
        connection = readonly_db(path)
        try:
            query = "SELECT claim_id,subject,predicate,object_id,polarity,evidence_rank,references_json FROM claim WHERE object_id LIKE 'GO:%'"
            for row in connection.execute(query):
                yield dict(row)
        finally:
            connection.close()
    else:
        yield from json_records(path)


def compile_nodes(args):
    ledger = Path(args.ledger).resolve()
    if not ledger.is_file():
        raise FileNotFoundError(ledger)
    paths = {
        "ledger": ledger,
        "ontology": source_path(args.ontology, TENSOR / "go-basic.obo.gz"),
        "concepts": source_path(args.concepts, TENSOR / "concepts.tsv"),
        "nodes": source_path(args.nodes, TENSOR / "node_index.tsv"),
        "policy": source_path(args.policy, TENSOR / "benchmark_source_policy.json"),
    }
    nodes = index_table(paths["nodes"], "row_index", "node_id")
    concepts = index_table(paths["concepts"], "column_index", "concept_id")
    if not set(nodes.node_type).issubset({"gene", "pathway"}):
        raise ValueError("Node types must be gene or pathway.")
    terms, aliases, ancestors, version = ontology(paths["ontology"])
    for row in concepts.itertuples():
        item = terms.get(row.concept_id)
        if not item or item["obsolete"] or FACETS[item["namespace"]] != row.facet:
            raise ValueError(f"Frozen vocabulary disagrees with ontology: {row.concept_id}")
    node_index = dict(zip(nodes.node_id, nodes.row_index))
    node_types = nodes.node_type.to_numpy()
    concept_index = dict(zip(concepts.concept_id, concepts.column_index))
    blocked = {
        prefix + str(row[key])
        for row in read_json(paths["policy"])["direct_references"]
        for key, prefix in (("pmid", "PMID:"), ("doi", "DOI:"))
        if row.get(key)
    }
    out = prepare_output(args, list(paths.values()))
    lineage = None
    if args.lineage:
        lineage = sqlite3.connect(out / "feature_lineage.sqlite3")
        lineage.execute(
            "CREATE TABLE feature_evidence(node_index INTEGER, concept_index INTEGER, channel_index INTEGER, claim_id TEXT, source_go_id TEXT, evidence_rank INTEGER, projection_kind TEXT)"
        )
    values, counts, pending = {}, Counter(), []
    try:
        for claim in ledger_claims(ledger):
            original = str(claim.get("object_id", ""))
            if not original.startswith("GO:"):
                continue
            counts["GO_assertions"] += 1
            refs = claim.get("references", claim.get("references_json", []))
            refs = json.loads(refs) if isinstance(refs, str) else refs
            go = aliases.get(original, original)
            term = terms.get(go)
            subject = claim.get("subject")
            predicate = claim.get("predicate")
            rank = int(claim.get("evidence_rank", 0))
            if rank not in (0, 1, 2, 3):
                raise ValueError(f"Invalid ordinal rank in {claim.get('claim_id')}")
            if blocked.intersection(refs):
                counts["excluded_benchmark_source"] += 1
                continue
            if subject not in node_index or not term or term["obsolete"]:
                counts["excluded_identity_or_GO"] += 1
                continue
            ni, facet = int(node_index[subject]), FACETS[term["namespace"]]
            if node_types[ni] == "pathway" and (facet != "BP" or predicate != "has_process"):
                counts["excluded_pathway_type"] += 1
                continue
            qualification = 0 if predicate in DIRECT[facet] else 2 if predicate in QUALIFIED[facet] else None
            if qualification is None or rank == 0:
                counts["excluded_predicate_or_unranked"] += 1
                continue
            polarity = claim.get("polarity")
            if polarity not in ("positive", "negative"):
                raise ValueError(f"Invalid polarity in {claim.get('claim_id')}")
            negative = polarity == "negative"
            channel = qualification + int(negative)
            counts["eligible_assertions"] += 1
            for target in [go] if negative else ancestors(go):
                if target not in concept_index:
                    continue
                ci = int(concept_index[target])
                key = ni, ci * 5 + channel
                values[key] = max(values.get(key, 0), rank)
                values[ni, ci * 5 + 4] = 3
                counts["lineage_records"] += 1
                if lineage:
                    pending.append(
                        (
                            ni,
                            ci,
                            channel,
                            claim["claim_id"],
                            go,
                            rank,
                            "exact" if go == target else "safe_ancestor",
                        )
                    )
                    if len(pending) >= 20000:
                        lineage.executemany("INSERT INTO feature_evidence VALUES(?,?,?,?,?,?,?)", pending)
                        pending.clear()
        if lineage:
            lineage.executemany("INSERT INTO feature_evidence VALUES(?,?,?,?,?,?,?)", pending)
            lineage.execute(
                "CREATE INDEX by_feature ON feature_evidence(node_index,concept_index,channel_index)"
            )
            lineage.execute("CREATE INDEX by_claim ON feature_evidence(claim_id)")
            lineage.commit()
    finally:
        if lineage:
            lineage.close()
    coordinates = list(values)
    tensor = sparse.csr_matrix(
        (
            np.array(list(values.values()), dtype=np.float32) / 3,
            ([x[0] for x in coordinates], [x[1] for x in coordinates]),
        ),
        shape=(len(nodes), len(concepts) * 5),
        dtype=np.float32,
    )
    sparse.save_npz(out / "concept_features.npz", tensor)
    mask = np.vstack(
        [np.ones(len(concepts), dtype=np.uint8), (concepts.facet == "BP").to_numpy(dtype=np.uint8)]
    )
    np.save(out / "type_applicability.npy", mask)
    np.save(out / "node_types.npy", (nodes.node_type == "pathway").to_numpy(dtype=np.uint8))
    nodes.to_csv(out / "node_index.tsv", sep="\t", index=False)
    concepts.to_csv(out / "concepts.tsv", sep="\t", index=False)
    features = [
        dict(
            column_index=5 * row.column_index + i,
            concept_index=row.column_index,
            concept_id=row.concept_id,
            label=row.label,
            channel=channel,
        )
        for row in concepts.itertuples()
        for i, channel in enumerate(CHANNELS)
    ]
    pd.DataFrame(features).to_csv(out / "feature_index.tsv", sep="\t", index=False)
    report = dict(
        schema="perttrace.node_evidence.v1",
        ontology_version=version,
        shape=list(tensor.shape),
        num_concepts=len(concepts),
        channels=CHANNELS,
        counts=dict(counts),
        lineage_written=args.lineage,
        policy="fixed vocabulary; max rank/3; positive is_a/part_of; negative exact; pathway BP only",
        sources={key: fingerprint(path) for key, path in paths.items()},
    )
    write_json(out / "node_manifest.json", report)
    print(json.dumps({"output": str(out), "shape": report["shape"], "counts": report["counts"]}, indent=2))


STUDIES = HERE / "edge evidence" / "studies"
CUES = {
    "expression": r"transcript\w*|express\w*|mRNA|promoter\w*|RNA levels?",
    "activity": r"activit\w*|activat\w*|inactivat\w*|signal\w*",
    "abundance": r"protein levels?|degrad\w*|stabili\w*|abundance",
    "modification": r"\w*phosphorylat\w*|\w*acetylat\w*|ubiquitin\w*",
    "physical": r"bind\w*|bound|interact\w*|complex\w*|associat\w*",
    "function": r"pathway\w*|metaboli\w*|cataly\w*|enzym\w*|required|participat\w*",
}
GROUPS = {
    **CUES,
    "increase": r"up[- ]?regulat\w*|induc\w*|increas\w*|enhanc\w*|promot(?:e|es|ed|ing)",
    "decrease": r"down[- ]?regulat\w*|repress\w*|inhibit\w*|suppress\w*|reduc\w*|decreas\w*",
    "regulation": r"regulat\w*|mediat\w*|modulat\w*|target\w*|control\w*|dependent",
    "uncertainty": r"no|not|failed|may|might|could|suggest\w*|unclear|whether|hypothes\w*",
    "assay": r"ChIP|RNAi|siRNA|knock\w*|overexpress\w*|reporter|immunoblot\w*|RT-PCR|luciferase|microarray",
    "species": r"human\w*|mouse|murine|mice|rat|rats|yeast|bovine|rabbit",
    "cell": r"K[- ]?562|Hep[- ]?G2|Jurkat|RPE[- ]?1|HeLa|MCF[- ]?7|HEK[- ]?293T?|A549|U937",
    "condition": r"treat\w*|hypoxi\w*|irradiat\w*|differentiati\w*|stimulat\w*|drug\w*",
}
RX = {k: re.compile(r"\b(?:" + v + r")\b", re.I) for k, v in GROUPS.items()}


def sha(s):
    return hashlib.sha256(s.encode()).hexdigest()


@lru_cache(maxsize=20000)
def token(alias):
    return re.compile(
        r"(?<!\w)" + re.escape(alias) + r"(?!\w)", re.I if len(alias) > 2 else 0
    )


def find(names, text):
    return sorted({m.group() for n in names if n for m in token(n).finditer(text)})


def encode(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True)


def extract(out):
    out.mkdir(parents=True, exist_ok=False)
    counts = Counter()
    with ExitStack() as ctx:

        def db(name):
            uri = (STUDIES / (name + ".sqlite3")).as_uri() + "?mode=ro&immutable=1"
            c = ctx.enter_context(closing(sqlite3.connect(uri, uri=True)))
            c.row_factory = sqlite3.Row
            return c

        ref, graph, index = map(
            db, ["reference_evidence", "edge_knowledge", "passage_index"]
        )

        def writer(name):
            stream = ctx.enter_context(
                gzip.open(out / (name + ".jsonl.gz"), "wt", encoding="utf8")
            )

            def emit(row):
                stream.write(encode(row) + "\n")
                counts[name] += 1

            return emit

        pair, mention, paper = map(
            writer,
            ["pairs", "candidate_assertions", "publications"],
        )
        nodes = {
            x["node_id"]: x["symbol"] or x["name"]
            for x in graph.execute("select * from node")
        }
        fields = defaultdict(dict)
        for pid, field, text, h in index.execute(
            "select pmid,source_field,text,content_sha256 from source_text"
        ):
            if sha(text) != h:
                raise ValueError(pid)
            fields[pid][field] = text
        spans = defaultdict(list)
        for x in index.execute(
            "select * from passage where span_kind='sentence' or source_field='normalized_title' order by pmid,source_field,start_char"
        ):
            pid = x["pmid"]
            text = x["text"]
            if fields[pid][x["source_field"]][x["start_char"] : x["end_char"]] != text:
                raise ValueError(x["passage_id"])
            cues = {
                k: sorted(set(m.group() for m in pat.finditer(text)))
                for k, pat in RX.items()
            }
            spans[pid].append((x, {k: v for k, v in cues.items() if v}))
        links = defaultdict(list)
        for x in ref.execute(
            "select * from evidence where admission_status='included' order by pmid,edge_id,evidence_id"
        ):
            links[x["pmid"], x["edge_id"]].append(x)
        pubs = {x["pmid"]: x for x in ref.execute("select * from publication")}
        seen = set()
        for (pid, edge), rows in links.items():
            pub = pubs[pid]
            if pid not in seen:
                a = fields[pid]["normalized_abstract"]
                if sha(a) != pub["abstract_sha256"]:
                    raise ValueError(pid)
                paper(
                    dict(
                        pmid=pid,
                        doi=pub["doi"],
                        abstract_sha256=sha(a),
                        title=pub["title"],
                        sentence_count=sum(
                            x["span_kind"] == "sentence" for x, c in spans[pid]
                        ),
                        context_mentions={
                            k: sorted({w for x, c in spans[pid] for w in c.get(k, [])})
                            for k in ("species", "cell", "condition", "assay")
                        },
                    )
                )
                seen.add(pid)
            s, pr, t = graph.execute(
                "select source_id,predicate,target_id from edge where edge_id=?",
                (edge,),
            ).fetchone()
            base = dict(
                pmid=pid,
                edge_id=edge,
                source_id=s,
                target_id=t,
                predicate=pr,
                source=nodes[s],
                target=nodes[t],
                evidence_ids=[x["evidence_id"] for x in rows],
                abstract_sha256=pub["abstract_sha256"],
            )
            names = {"source": {nodes[s]}, "target": {nodes[t]}}
            for row in rows:
                v = json.loads(row["provenance_json"])
                for k in names:
                    matches = v.get("endpoint_matches", {}).get(k, [])
                    if k == "source":
                        matches = matches + v.get("gene_matches", [])
                    names[k].update(
                        m["text"]
                        for m in matches
                        if isinstance(m, dict) and m.get("text")
                    )
            ids = []
            for x, cues in spans[pid]:
                text = x["text"]
                left = find(names["source"], text)
                if not left:
                    continue
                right = find(names["target"], text)
                gp = pr == "member_of_pathway"
                if not (right or gp) or not (
                    set(cues) & (set(CUES) | {"increase", "decrease", "regulation"})
                ):
                    continue
                if (
                    gp
                    and not right
                    and not set(cues) & {"function", "activity", "physical"}
                ):
                    continue
                cid = "CAND:" + sha(edge + ":" + pid + ":" + x["passage_id"])
                ids.append(cid)
                mention(
                    dict(
                        **base,
                        claim_id=cid,
                        passage_id=x["passage_id"],
                        field=x["source_field"],
                        start=x["start_char"],
                        end=x["end_char"],
                        passage=text,
                        passage_sha256=sha(text),
                        source_mentions=left,
                        target_mentions=right,
                        trigger_terms=cues,
                        match="both_mentions" if right else "reaction_context_only",
                        readout_hints=sorted(set(CUES) & set(cues)),
                        stance="undetermined",
                        biological_sign="unknown",
                        stage="extracted",
                        method="lexical_v1"
                    )
                )
                counts["both_mentions" if right else "reaction_context_only"] += 1
            pair(
                dict(
                    **base,
                    tiers=sorted({x["tier"] for x in rows}),
                    candidate_ids=ids,
                    native_contexts=[json.loads(x["context_json"]) for x in rows],
                    historical_claim_ids=[
                        c["relation_claim_id"]
                        for x in rows
                        for c in json.loads(x["provenance_json"]).get(
                            "original_claim_details", []
                        )
                    ]
                )
            )
            counts[
                "pairs_with_candidates" if ids else "pairs_without_hit"
            ] += 1
            counts["links"] += len(rows)
    if counts["pairs"] != len(links) or counts["publications"] != len(seen):
        raise ValueError("Incomplete reference screen.")
    return counts["pairs"]


RULES = {
    "positive_expression": r"(?:activates?|induces?|increases?|enhances?|stimulates?|up[- ]?regulates?|promotes?)",
    "negative_expression": r"(?:represses?|inhibits?|decreases?|down[- ]?regulates?|suppresses?|reduces?)",
    "expression": r"(?:regulates?|controls?|modulates?)",
    "physical": r"(?:binds?(?: to)?|interacts? with|associates? with)",
    "phosphorylation": r"phosphorylates?",
}
EXPR = r"(?:gene |mRNA |messenger RNA |transcriptional )?(?:expression|transcription|promoter activity)"
MOD = r"(?:(?:directly|also|specifically|strongly|positively|negatively|significantly|selectively|transcriptionally|physically)\s+){0,2}"


def propositions(d):
    text = d["passage"]

    def positions(names):
        for n in sorted(names, key=len, reverse=True):
            for m in re.finditer(r"(?<!\w)" + re.escape(n) + r"(?!\w)", text):
                yield m

    for s in positions(d["source_mentions"]):
        for t in positions(d["target_mentions"]):
            if s.group().lower() == t.group().lower() or s.end() >= t.start():
                continue
            gap = text[s.end() : t.start()]
            if not gap.startswith(" ") or len(gap) > 125:
                continue
            if re.search(
                r"\b(?:inhibition|knockdown|depletion|loss|suppression|silencing|activation|overexpression|absence|expression) of (?:the )?$",
                text[: s.start()],
                re.I,
            ):
                continue
            for kind, verb in RULES.items():
                mid = gap.strip()
                if kind.endswith("expression"):
                    pattern = MOD + verb + r"\s+(?:the )?" + EXPR + r" of"
                    if not (
                        re.fullmatch(pattern, mid, re.I)
                        or (
                            re.fullmatch(MOD + verb, mid, re.I)
                            and re.match(r"\s+" + EXPR + r"\b", text[t.end() :], re.I)
                        )
                    ):
                        continue
                elif not re.fullmatch(MOD + verb.strip(), mid, re.I):
                    continue
                yield dict(
                    candidate_id=d["claim_id"],
                    edge_id=d["edge_id"],
                    pmid=d["pmid"],
                    source_id=d["source_id"],
                    target_id=d["target_id"],
                    source_text=s.group(),
                    target_text=t.group(),
                    observed_relation=kind,
                    linking_words=mid,
                    proposed_edge_predicate=d["predicate"],
                    passage_id=d["passage_id"],
                    abstract_sha256=d["abstract_sha256"],
                    passage=d["passage"],
                    flags=d["trigger_terms"],
                    stage="extracted",
                    stance="undetermined",
                    subject_offset=d["start"] + s.start(),
                    object_offset=d["start"] + t.start(),
                )


ASSERTIONS = STUDIES / "assertions.jsonl.gz"
GENERIC = set(
    "complex mediated transcription mrna processing strand assembly proteins nuclear protein genes gene activity expression dependent response cell associated containing beta formation initiation cellular binding regulation positive negative induced signaling pathway activation events signaling signalling interactions receptor control factor involving process factors development type human molecular regulation function".split()
)
NEG = re.compile(
    r"\b(?:no|not|neither|failed|whether|hypothes\w*|unclear|unknown|might|could)\b",
    re.I,
)
OTHER = re.compile(
    r"\b(?:mice|mouse|murine|rats?|bovine|porcine|zebrafish|yeast|drosophila|rabbit|chicken|xenopus)\b",
    re.I,
)
HUMAN = re.compile(
    r"\b(?:humans?|K[- ]?562|Hep[- ]?G2|Jurkat|RPE[- ]?1|HeLa|MCF[- ]?7|HEK[- ]?293T?|A549|U937)\b",
    re.I,
)
TREATMENT = re.compile(
    r"\b(?:etoposide|N1IC|PMA|resveratrol|hypoxia|irradiat\w*|drug|treated|treatment|stimulated)\b",
    re.I,
)


def decide(pair, hit, links):
    text = hit["passage"]
    if NEG.search(text):
        return None, "negated_or_uncertain"
    if OTHER.search(text) and not HUMAN.search(text):
        return None, "nonhuman_passage"
    if pair["predicate"] in (
        "regulates_expression_of",
        "candidate_regulates_expression_of",
    ):
        for p in propositions(hit):
            kind = p["observed_relation"]
            if kind.endswith("expression"):
                return (
                    dict(
                        method="directional_expression",
                        biological_sign={
                            "positive_expression": "positive",
                            "negative_expression": "negative",
                        }.get(kind, "unknown"),
                        trigger=p["linking_words"],
                        subject=p["source_text"],
                        object=p["target_text"],
                    ),
                    None,
                )
        return None, "no_directional_expression"
    if pair["predicate"] == "member_of_pathway":
        if not links:
            return None, "no_reaction_link"
        if not set(hit["readout_hints"]) & {"function", "activity", "physical"}:
            return None, "no_functional_cue"
        rx, tokens = links
        terms = sorted(
            set(tokens)
            - GENERIC
            - {pair["source"].lower()}
            - {v.lower() for v in hit["source_mentions"]}
        )
        if not terms:
            return None, "no_distinct_pathway_term"
        return (
            dict(
                method="reaction_link_with_text",
                reaction_ids=rx,
                pathway_terms=terms,
                biological_sign="not_applicable",
            ),
            None,
        )
    return None, "unsupported_predicate"


def write_assertions(src, out, expected_pairs):
    out.mkdir(parents=True, exist_ok=False)
    db = sqlite3.connect(
        (STUDIES / "reference_evidence.sqlite3").as_uri() + "?mode=ro&immutable=1",
        uri=True,
    )
    links = {}
    for e, pid, v in db.execute(
        "select edge_id,pmid,provenance_json from evidence where admission_status='included' and tier='reaction_context'"
    ):
        v = json.loads(v)
        if v.get("reaction_ids"):
            links[e, pid] = v["reaction_ids"], v["pathway_token_matches"]
    db.close()
    pubs = {x["pmid"]: x for x in json_records(src / "publications.jsonl.gz")}
    hits = defaultdict(list)
    for h in json_records(src / "candidate_assertions.jsonl.gz"):
        hits[h["edge_id"], h["pmid"]].append(h)
    counts = Counter()
    with gzip.open(
        out / "assertions.jsonl.gz", "xt", encoding="utf8"
    ) as dst, gzip.open(out / "decisions.jsonl.gz", "xt", encoding="utf8") as log:
        for pair in json_records(src / "pairs.jsonl.gz"):
            k = pair["edge_id"], pair["pmid"]
            pub = pubs[k[1]]
            record = {
                i: pair[i]
                for i in (
                    "source_id",
                    "target_id",
                    "predicate",
                    "edge_id",
                    "pmid",
                    "evidence_ids",
                    "abstract_sha256",
                )
            }
            decisions = {}
            selected = []
            for h in hits.pop(k, []):
                proof, reason = decide(pair, h, links.get(k))
                if proof is not None:
                    proof.update(
                        {
                            i: h[i]
                            for i in (
                                "passage_id",
                                "passage",
                                "passage_sha256",
                                "start",
                                "end",
                                "field",
                            )
                        }
                    )
                    selected.append(proof)
                decisions[h["claim_id"]] = reason or "included"
            if selected:
                counts["included"] += 1
                counts[selected[0]["method"]] += 1
                record.update(
                    claim_id="AUTO:" + sha("v1|" + k[0] + "|" + k[1]),
                    doi=pub["doi"],
                    mentions=pub["context_mentions"],
                    proofs=selected,
                )
                dst.write(encode(record) + "\n")
            else:
                counts["excluded"] += 1
            counts["sentences"] += len(decisions)
            log.write(
                encode(
                    dict(
                        edge_id=k[0],
                        pmid=k[1],
                        status="included" if selected else "excluded",
                        reason=None
                        if selected
                        else "no_qualifying_span"
                        if decisions
                        else "no_candidate",
                        sentence_decisions=decisions,
                    )
                )
                + "\n"
            )
    if hits or counts["included"] + counts["excluded"] != expected_pairs:
        raise ValueError("Incomplete input")
    counts["publications"] = len(pubs)
    (out / "summary.json").write_text(json.dumps(counts, indent=2), encoding="utf8")
    print(counts)


def normalize(name):
    return re.sub(r"[^a-z0-9]", "", name.lower())


def eligible(path, policy, context):
    refs = policy["direct_references"]
    bad = {str(v["pmid"]) for v in refs if v.get("pmid")}
    dois = {v["doi"].lower() for v in refs if v.get("doi")}
    audit = []
    accepted = []
    for q in json_records(path):
        reason = None
        fields = q["mentions"]
        cells = {normalize(x) for x in fields["cell"]}
        match = normalize(context) in cells
        proofs = q["proofs"]
        if not proofs or any(sha(p["passage"]) != p["passage_sha256"] for p in proofs):
            raise ValueError(q["claim_id"])
        if q["pmid"] in bad or (q["doi"] or "").lower() in dois:
            reason = "benchmark_publication"
        elif (
            fields["species"]
            and not HUMAN.search(" ".join(fields["species"]))
            and not cells
        ):
            reason = "nonhuman_only"
        elif not match and cells and not any(HUMAN.search(c) for c in fields["cell"]):
            reason = "incompatible_cell"
        elif all(TREATMENT.search(p["passage"]) for p in proofs):
            reason = "treatment_specific_passage"
        usable = [p for p in proofs if not TREATMENT.search(p["passage"])]
        p = (usable or proofs)[0]
        row = dict(
            original_edge_id=q["edge_id"],
            evidence_id=q["evidence_ids"][0],
            pmid=q["pmid"],
            claim_id=q["claim_id"],
            source_id=q["source_id"],
            target_id=q["target_id"],
            predicate=q["predicate"],
            method=p["method"],
            stance="supports",
            biological_sign=p["biological_sign"],
            context=dict(
                target=context,
                mentions=fields,
                scope="target_mentioned" if match else "transferable_prior",
            ),
            source_file="passage_index.sqlite3",
            locator=p["passage_id"],
            source_sha256=p["passage_sha256"],
            eligible=reason is None,
            exclusion_reason=reason,
        )
        audit.append(row)
        if reason is None:
            accepted.append(row)
    return accepted, audit


def extract_edges(args):
    """Extract and aggregate one literature prior per relationship and PMID."""
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp) / "screen"
        expected_pairs = extract(folder)
        write_assertions(folder, args.out, expected_pairs)


def review_rows(path):
    """JSONL uses original v3 evidence rows, including provenance_json.

    An equivalent decoded provenance/original_claim_details object is accepted.
    Only current source_reviewed + included records enter the eligibility gate.
    """
    if path.suffix in (".sqlite3", ".sqlite", ".db"):
        connection = readonly_db(path)
        try:
            for row in connection.execute(
                "SELECT * FROM evidence WHERE tier='source_reviewed' AND admission_status='included' ORDER BY evidence_id"
            ):
                yield dict(row)
        finally:
            connection.close()
    else:
        for row in json_records(path):
            if row.get("tier") == "source_reviewed" and row.get("admission_status") == "included":
                yield row


def edge_identity(source, predicate, target):
    if predicate == "functional_association" and target < source:
        source, target = target, source
    payload = json.dumps(
        [source, predicate, target], ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    return "EDGE:" + hashlib.sha256(payload.encode()).hexdigest()[:32]


def eligible_claims(reviews, policy, context):
    """Apply the strict baseline cell-line gate independently per context."""
    forbidden = {str(r["pmid"]) for r in policy["direct_references"] if r.get("pmid")}
    forbidden_dois = {str(r["doi"]).lower() for r in policy["direct_references"] if r.get("doi")}
    accepted, audit = [], []
    for row in review_rows(reviews):
        provenance = row.get("provenance", row.get("provenance_json", {}))
        provenance = json.loads(provenance) if isinstance(provenance, str) else provenance
        claims = provenance.get("original_claim_details", row.get("original_claim_details", []))
        for claim in claims:
            ctx = claim.get("context", {})
            cell = str(ctx.get("cell_line", ""))
            reason = None
            if str(row.get("pmid", "")) in forbidden or claim.get("doi", "").lower() in forbidden_dois:
                reason = "benchmark_publication"
            elif claim.get("final_admission_status") != "accepted":
                reason = "claim_not_admitted"
            elif claim.get("evidence_tier_candidate") != "source_reviewed_primary":
                reason = "not_source_reviewed_primary"
            elif ctx.get("taxon") != "NCBITaxon:9606":
                reason = "unknown_or_nonhuman_species"
            elif context.casefold() not in cell.casefold():
                reason = f"no_explicit_{context}_context"
            elif cell.strip().casefold() != context.casefold():
                reason = "qualified_cell_context_not_transferable"
            elif str(ctx.get("state", "")).lower().strip() not in (
                "",
                "unknown",
                "cancer cells",
                context.lower(),
                "baseline",
                "untreated",
                "cultured cells",
            ):
                reason = "required_state_not_demonstrated_in_matched_controls"
            elif any(
                word in str(ctx.get("intervention", "")).lower()
                for word in ("etoposide", "drug", "hypoxia", "irradiation", "n1ic")
            ):
                reason = "additional_treatment_not_demonstrated_in_matched_controls"
            elif claim.get("stance") not in ("supports", "contradicts", "refutes"):
                reason = "unsupported_stance"
            elif not claim.get("materialized_source_sha256") or not claim.get("passage_locator"):
                reason = "missing_source_passage_provenance"
            elif not str(row.get("pmid", "")).isdigit() or any(
                not claim.get(k) for k in ("source_id", "target_id", "predicate", "relation_claim_id")
            ):
                reason = "missing_claim_or_publication_identity"
            record = dict(
                evidence_id=row.get("evidence_id"),
                original_edge_id=row.get("edge_id"),
                pmid=str(row.get("pmid", "")),
                claim_id=claim.get("relation_claim_id"),
                source_id=claim.get("source_id"),
                target_id=claim.get("target_id"),
                predicate=claim.get("predicate"),
                stance=claim.get("stance"),
                biological_sign=claim.get("biological_sign"),
                context=ctx,
                locator=claim.get("passage_locator"),
                source_file=claim.get("source_file"),
                source_sha256=claim.get("materialized_source_sha256"),
                eligible=reason is None,
                exclusion_reason=reason,
            )
            if claim.get("experiment_id"):
                record["experiment_id"] = str(claim["experiment_id"])
            audit.append(record)
            if reason is None:
                accepted.append(record)
    return accepted, audit


def edge_score(supports, contradicts):
    """Count each study once. A study with both stances contributes to neither."""
    positive, negative = set(supports), set(contradicts)
    npos, nneg = len(positive - negative), len(negative - positive)
    return npos, nneg, (npos - nneg) / (npos + nneg + 1)


def graph_frames(graph_path, relation_path, nodes, measured, accepted):
    with np.load(graph_path, allow_pickle=False) as archive:
        indices, types = archive["edge_index"], archive["relation_type"]
    predicates = read_json(relation_path)
    if indices.ndim != 2 or indices.shape[0] != 2 or types.shape != (indices.shape[1],):
        raise ValueError("Graph requires edge_index[2,E] and relation_type[E].")
    if not np.issubdtype(indices.dtype, np.integer) or not np.issubdtype(types.dtype, np.integer):
        raise ValueError("Graph indices must be integers.")
    if indices.size and (indices.min() < 0 or indices.max() >= len(nodes)):
        raise ValueError("Graph endpoints exceed the fixed node index.")
    if types.size and (types.min() < 0 or types.max() >= len(predicates)):
        raise ValueError("Graph relation indices exceed relation_index.json.")
    if len(predicates) != len(set(predicates)):
        raise ValueError("Duplicate relation names.")
    gene_slots = defaultdict(list)
    for row in measured.itertuples():
        gene_slots[int(row.global_node_index)].append(str(row.source_symbol))
    pathways = nodes[nodes.node_type == "pathway"].copy()
    path_slots = dict(zip(pathways.row_index, pathways.node_id))
    gene_mask, path_mask = np.isin(indices, list(gene_slots)), np.isin(indices, list(path_slots))
    studies = defaultdict(lambda: {"supports": set(), "contradicts": set(), "claims": set()})
    for claim in accepted:
        predicate = claim["predicate"]
        if predicate == "regulates_expression_of":
            predicate = RELATIONS["tg"]
        key = edge_identity(claim["source_id"], predicate, claim["target_id"])
        stance = "supports" if claim["stance"] == "supports" else "contradicts"
        study = "experiment:" + claim["experiment_id"] if claim.get("experiment_id") else claim["pmid"]
        studies[key][stance].add(study)
        studies[key]["claims"].add(claim["claim_id"])
    frames, matched, conflicting = {}, set(), {}
    node_ids = nodes.node_id.to_numpy()
    for relation, predicate in RELATIONS.items():
        mask = (
            types == predicates.index(predicate)
            if predicate in predicates
            else np.zeros(len(types), dtype=bool)
        )
        mask &= (
            gene_mask.all(0)
            if relation in ("gg", "tg")
            else gene_mask[0] & path_mask[1]
            if relation == "gp"
            else path_mask.all(0)
        )
        rows = []
        for source, target in indices[:, mask].T:
            eid = edge_identity(str(node_ids[source]), predicate, str(node_ids[target]))
            ev = studies.get(eid, {"supports": set(), "contradicts": set(), "claims": set()})
            npos, nneg, score = edge_score(ev["supports"], ev["contradicts"])
            if eid in studies:
                matched.add(eid)
            if ev["supports"] & ev["contradicts"]:
                conflicting[eid] = sorted(ev["supports"] & ev["contradicts"])
            shared = dict(
                edge_id=eid,
                predicate=predicate,
                n_support=npos,
                n_contradict=nneg,
                evidence_score=score,
                evidence_claim_ids=";".join(sorted(ev["claims"])),
            )
            if relation == "pp":
                rows.append(
                    dict(src=path_slots[target], dst=path_slots[source], reverse_of_card=True, **shared)
                )
            else:
                targets = gene_slots[target] if relation in ("gg", "tg") else [path_slots[target]]
                for src in gene_slots[source]:
                    for dst in targets:
                        rows.append(dict(src=src, dst=dst, reverse_of_card=False, **shared))
                        if relation == "gg":
                            rows.append(dict(src=dst, dst=src, reverse_of_card=True, **shared))
        frame = (
            pd.DataFrame(rows, columns=EDGE_COLUMNS)
            .sort_values(["dst", "src"], kind="stable")
            .reset_index(drop=True)
        )
        if frame[["src", "dst"]].duplicated().any():
            raise ValueError(f"Duplicate computational arcs in {relation}")
        frames[relation] = frame
    return (
        frames,
        pathways,
        {
            "eligible_edges_absent_from_export": sorted(set(studies) - matched),
            "both_stance_PMIDs_excluded_from_counts": conflicting,
        },
    )


def compile_edges(args):
    automatic = not (args.reviews_jsonl or args.reviews_db)
    tensor_dir = args.node_artifacts or TENSOR
    if args.context in ("Jurkat", "HepG2") and not args.node_artifacts:
        tensor_dir = TENSOR / "nadig"
    graph_dir = ROOT / "prior graph"
    paths = {
        "nodes": source_path(args.nodes, tensor_dir / "node_index.tsv"),
        "tensor": source_path(args.tensor, tensor_dir / "concept_features.npz"),
        "features": source_path(args.feature_index, tensor_dir / "feature_index.tsv"),
        "applicability": source_path(args.applicability, tensor_dir / "type_applicability.npy"),
        "measured": source_path(args.measured, graph_dir / "alignment" / "adamson.tsv"),
        "graph": source_path(args.graph, graph_dir / "edge_index.npz"),
        "relations": source_path(args.relations, graph_dir / "relation_index.json"),
        ("automatic_assertions" if automatic else "reviews"): source_path(
            args.reviews_jsonl or args.reviews_db, getattr(args, "assertions", None) or ASSERTIONS
        ),
        "policy": source_path(args.policy, TENSOR / "benchmark_source_policy.json"),
    }
    if args.context != "K562" and not args.measured:
        raise ValueError("Specify --measured for non-Adamson contexts.")
    graph_nodes = pd.read_csv(paths["graph"].with_name("nodes.tsv"), sep="\t")
    nodes = index_table(paths["nodes"], "row_index", "node_id")
    if graph_nodes.node_id.tolist() != nodes.node_id.tolist()[: len(graph_nodes)]:
        raise ValueError("Graph and tensor node orders differ.")
    measured = index_table(paths["measured"], "matrix_feature_index", "source_symbol")
    features = index_table(paths["features"], "column_index", "column_index")
    tensor = sparse.load_npz(paths["tensor"]).tocsr()
    mask = np.load(paths["applicability"], allow_pickle=False)
    nconcepts = len(features) // 5
    if len(features) % 5 or tensor.shape != (len(nodes), len(features)) or mask.shape != (2, nconcepts):
        raise ValueError("Node tensor, fixed feature index and applicability dimensions disagree.")
    if features.channel.tolist() != list(CHANNELS) * nconcepts:
        raise ValueError("Feature channel order differs from the five-channel contract.")
    if not np.array_equal(features.concept_index.to_numpy(), np.repeat(np.arange(nconcepts), 5)):
        raise ValueError("Feature concept indices are not aligned.")
    slots = measured.global_node_index.to_numpy(dtype=np.int64)
    if slots.size and (slots.min() < 0 or slots.max() >= len(nodes)):
        raise ValueError("Measured-gene mapping exceeds fixed node index.")
    if (
        nodes.iloc[slots].node_id.tolist() != measured.node_id.tolist()
        or not (nodes.iloc[slots].node_type == "gene").all()
    ):
        raise ValueError("Measured identities do not match their frozen global row indices.")
    if automatic:
        accepted, audit = eligible(
            paths["automatic_assertions"], read_json(paths["policy"]), args.context
        )
    else:
        accepted, audit = eligible_claims(paths["reviews"], read_json(paths["policy"]), args.context)
    frames, pathways, mapping_audit = graph_frames(
        paths["graph"], paths["relations"], nodes, measured, accepted
    )
    out = prepare_output(args, list(paths.values()))
    gene_mask, path_mask = np.repeat(mask[0], 5), np.repeat(mask[1], 5)
    gene_features = tensor[slots].multiply(gene_mask).tocsr().astype(np.float32)
    path_features = tensor[pathways.row_index.to_numpy()].multiply(path_mask).tocsr().astype(np.float32)
    sparse.save_npz(out / "gene_metadata.npz", gene_features)
    sparse.save_npz(out / "pathway_metadata.npz", path_features)
    np.save(out / "gene_applicability.npy", gene_mask)
    np.save(out / "pathway_applicability.npy", path_mask)
    features["feature_id"] = features.concept_id + "::" + features.channel
    features.to_csv(out / "feature_dictionary.csv", index=False)
    genes = measured.rename(columns={"source_symbol": "gene"}).copy()
    genes["is_tf"] = genes.gene.isin(frames["tg"].src).astype(int)
    genes.to_csv(out / "genes.csv", index=False)
    pathways.rename(columns={"node_id": "pathway", "name": "pathway_name"}).to_csv(
        out / "pathways.csv", index=False
    )
    measured.to_csv(out / "gene_alignment.tsv", sep="\t", index=False)
    for relation, frame in frames.items():
        frame.to_csv(out / f"edges_{relation}.csv", index=False)
    with (out / "evidence_audit.jsonl").open("w", encoding="utf-8") as stream:
        for record in audit:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    write_json(out / "edge_mapping_audit.json", mapping_audit)
    coverage = {
        "reviewed_claim_records": len(audit),
        "eligible_claim_records": len(accepted),
        "exclusion_reasons": dict(Counter(r["exclusion_reason"] for r in audit if not r["eligible"])),
        "nonzero_scores": {key: int((frame.evidence_score != 0).sum()) for key, frame in frames.items()},
    }
    report = dict(
        schema="perttrace.context_evidence.v1",
        context=args.context,
        num_features=len(features),
        num_concepts=nconcepts,
        num_genes=len(genes),
        num_unique_gene_nodes=measured.node_id.nunique(),
        num_pathways=len(pathways),
        edges={key: len(frame) for key, frame in frames.items()},
        evidence_coverage=coverage,
        expression_prepared=False,
        edge_evidence_policy=f"current source-reviewed primary; exact human {args.context}; strict state/treatment gate; unique PMID/edge/stance; both-stance PMID omitted",
        graph_policy={
            "gg": "undirected biological association; two computational arcs",
            "tg": "TF-to-target expression candidates",
            "gp": "gene-to-pathway membership",
            "pp": "parent-to-child; reverse of frozen child-to-parent card",
        },
        sources={key: fingerprint(path) for key, path in paths.items()},
    )
    if automatic:
        coverage["automatic_claim_records"] = coverage.pop("reviewed_claim_records")
        report["schema"] = "perttrace.automatic_priors.v1"
        report["edge_evidence_policy"] = (
            "Automated weak priors. Directional expression or reaction-linked functional "
            "text with a pathway term. Allow context transfer and unspecified species. "
            "Exclude benchmark sources, nonhuman-only records and treatment-specific spans. "
            "One positive proxy per edge and PMID. No explicit contradiction extraction."
        )
    write_json(out / "evidence_manifest.json", report)
    print(json.dumps({"output": str(out), "edges": report["edges"], "evidence_coverage": coverage}, indent=2))


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("compile-nodes", "compile-edges"):
        command = commands.add_parser(name)
        command.add_argument(
            "--out",
            type=Path,
            default=ROOT / "artifacts" / ("node_evidence" if name == "compile-nodes" else "adamson_evidence"),
        )
        command.add_argument(
            "--nodes", type=Path, help="Fixed node_index.tsv; global graph row order must agree."
        )
        command.add_argument("--policy", type=Path, help="Frozen benchmark_source_policy.json.")
    screen = commands.add_parser("extract-edges", help="Extract literature priors from the study databases.")
    screen.add_argument("--out", required=True, type=Path, help="New directory for the assertion ledger and decisions.")
    screen.set_defaults(run=extract_edges)
    node = commands.choices["compile-nodes"]
    node.add_argument(
        "--ledger",
        type=Path,
        default=HERE / "node evidence" / "claims" / "trace.sqlite3",
        help="Accepted claim SQLite or atomic_claims.jsonl[.gz]; read-only.",
    )
    node.add_argument("--ontology", type=Path, help="Frozen go-basic.obo[.gz].")
    node.add_argument(
        "--concepts", type=Path, help="Fixed concepts.tsv; vocabulary selection is not repeated."
    )
    node.add_argument("--lineage", action="store_true", help="Write feature_lineage.sqlite3 (can be large).")
    node.set_defaults(run=compile_nodes)
    edge = commands.choices["compile-edges"]
    edge.add_argument(
        "--node-artifacts", type=Path, help="Use outputs of compile-nodes for node tensor/index/mask."
    )
    for option in ("tensor", "feature-index", "applicability", "measured", "graph", "relations"):
        edge.add_argument("--" + option, type=Path)
    reviews = edge.add_mutually_exclusive_group()
    reviews.add_argument("--assertions", type=Path, help="Assertion ledger from extract-edges.")
    reviews.add_argument(
        "--reviews-jsonl", type=Path, help="Exported current v3 evidence rows, optionally gzip compressed."
    )
    reviews.add_argument("--reviews-db", type=Path, help="Current v3 reference_evidence.sqlite3.")
    edge.add_argument("--context", default="K562", choices=["K562", "RPE1", "Jurkat", "HepG2"])
    edge.set_defaults(run=compile_edges)
    args = parser.parse_args(argv)
    args.run(args)


if __name__ == "__main__":
    main()

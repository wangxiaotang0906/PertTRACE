"""Build node features and edge evidence from frozen sources.

compile-nodes encodes the atomic claim ledger. extract-edges processes local
titles and abstracts. compile-edges maps evidence to a dataset panel.
"""
from __future__ import annotations

import argparse
import csv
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
        pathway_names = dict(graph.execute(
            "SELECT node_id,name FROM node WHERE node_id LIKE 'R-HSA-%'"
        ))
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
            if pr == "member_of_pathway" and pathway_names.get(t):
                names["target"].add(pathway_names[t])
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
                membership_denial = gp and right and DENIAL.search(text)
                if not membership_denial and not right and (not gp or not (
                    set(cues) & (set(CUES) | {"increase", "decrease", "regulation"})
                )):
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
                )
            )
            counts[
                "pairs_with_candidates" if ids else "pairs_without_hit"
            ] += 1
            counts["links"] += len(rows)
        additional_pairs(spans, seen, links, nodes, pubs, graph, pair, mention, counts)
    if counts["pairs"] != len(links) + counts["additional_pairs"] or counts["publications"] != len(seen):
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
STANCES = ("supports", "contradicts")
METHOD_STANCE = {
    "expression_clause": "supports",
    "expression_response": "supports",
    "transcription_target": "supports",
    "expression_shorthand": "supports",
    "expression_denial": "contradicts",
    "directional_expression": "supports",
    "reaction_link_with_text": "supports",
    "explicit_membership": "supports",
    "expression_target": "supports",
    "promoter_expression": "supports",
    "explicit_expression_denial": "contradicts",
    "explicit_membership_denial": "contradicts",
}
SPECULATIVE = re.compile(
    r"\b(?:whether|hypothes\w*|unclear|unknown|might|could|may|possibly|suggest\w*|"
    r"if|unlikely|seem\w*|apparently|question|no evidence|not known|cannot exclude)\b|\?", re.I
)
UNCERTAIN = re.compile(r"\b(?:whether|hypothes\w*|unclear|unknown|might|could)\b", re.I)
DENIAL = re.compile(r"\b(?:no|not|neither|failed|unaffected|independent|unchanged|dispensable)\b", re.I)
GENE = r"[A-Za-z0-9][\w-]*"
READOUT = r"(?:gene expression|expression|mRNA expression|transcription)"
DENIAL_PATTERNS = [
    rf"(?P<t>{GENE}) {READOUT} (?:is|was) not (?:regulated|controlled|modulated) by (?P<s>{GENE})",
    rf"(?:expression|transcription) of (?P<t>{GENE}) (?:is|was) not regulated by (?P<s>{GENE})",
    rf"(?P<s>{GENE}) (?:does|did) not (?:regulate|control|modulate) (?P<t>{GENE}) {READOUT}",
    rf"(?P<s>{GENE}) (?:does|did) not (?:regulate|control|modulate) (?:the )?{READOUT} of (?P<t>{GENE})",
    rf"\((?P<t>{GENE})\) gene, (?:the |this )(?:native |endogenous ){0,2}gene (?:is|was) not regulated by (?P<s>{GENE})",
]
EXPLICIT = [re.compile(r"(?<![\w-])" + pat + r"(?![\w-])", re.I) for pat in DENIAL_PATTERNS]


def expression_denials(text):
    """Require a negated regulatory predicate, two named endpoints and an expression readout."""
    if not DENIAL.search(text) or SPECULATIVE.search(text):
        return
    for pattern in EXPLICIT:
        for m in pattern.finditer(text):
            if re.search(r"\b(?:mutant|mutated|truncated|dominant-negative|neither)\s+$", text[:m.start()], re.I):
                continue
            if re.match(r"\s+(?:alone|only|mutants?|variants?|inhibitors?|deficiency|antisense)\b", text[m.end():], re.I):
                continue
            yield m.group("s"), m.group("t"), m.group()


def gene_aliases():
    """Use only unambiguous symbols and aliases in the frozen human reference."""
    table = ROOT / "biological priors/node/raw/reference/hgnc/2026-08-20/hgnc_complete_set.txt"
    aliases = defaultdict(set)
    with table.open(encoding="utf-8-sig") as stream:
        for g in csv.DictReader(stream, delimiter="\t"):
            if g["status"] != "Approved":
                continue
            for field in ("symbol", "prev_symbol", "alias_symbol", "alias_name"):
                for name in g[field].split("|"):
                    if len(name) >= 3 and re.fullmatch(GENE, name):
                        aliases[name.casefold()].add(g["hgnc_id"])
    return {k: next(iter(v)) for k, v in aliases.items() if len(v) == 1}


def additional_pairs(spans, seen, links, nodes, pubs, graph, pair, mention, counts):
    """Look for additional graph relationships in the same publication corpus."""
    aliases = gene_aliases()
    candidates = defaultdict(list)

    @lru_cache(maxsize=200000)
    def lookup(source, target):
        for pr in ("regulates_expression_of", RELATIONS["tg"]):
            row = graph.execute(
                "SELECT edge_id FROM edge WHERE source_id=? AND predicate=? AND target_id=?",
                (source, pr, target),
            ).fetchone()
            if row:
                return pr, row[0]
        return None

    for pid in sorted(seen):
        for x, cues in spans[pid]:
            text = x["text"]
            if not re.search(r"express|transcript|promoter|mRNA|RNA levels?|target|regulat|induc|repress", text, re.I):
                continue
            found = defaultdict(set)
            for m in re.finditer(r"(?<![\w-])[A-Za-z0-9][\w-]{2,}(?![\w-])", text):
                name = m.group()
                if name.isalpha() and not name.isupper() and name.lower() in GENERIC:
                    continue
                if name.isalpha() and name.islower():
                    continue
                gene = aliases.get(name.casefold())
                if gene in nodes:
                    found[gene].add(name)
            for s, t, _ in expression_denials(text):
                for name in (s, t):
                    gene = aliases.get(name.casefold())
                    if gene in nodes:
                        found[gene].add(name)
            for source in found:
                for target in found:
                    if source == target:
                        continue
                    relation = lookup(source, target)
                    if not relation:
                        continue
                    pr, eid = relation
                    if (pid, eid) in links:
                        continue
                    candidates[pid, eid].append(
                        (source, pr, target, x, sorted(found[source]), sorted(found[target]), cues)
                    )
    for (pid, eid), rows in sorted(candidates.items()):
        source, pr, target = rows[0][:3]
        base = dict(pmid=pid, edge_id=eid, source_id=source, target_id=target,
                    source=nodes[source], target=nodes[target], predicate=pr,
                    abstract_sha256=pubs[pid]["abstract_sha256"],
                    evidence_ids=["TEXT:" + sha(eid + ":" + pid)], origin="corpus_search")
        pair(base)
        counts["additional_pairs"] += 1
        for _, _, _, x, s, t, cues in rows:
            mention(dict(**base, claim_id="CAND:" + sha(eid + ":" + pid + ":" + x["passage_id"]),
                         passage_id=x["passage_id"], field=x["source_field"],
                         start=x["start_char"], end=x["end_char"], passage=x["text"],
                         passage_sha256=sha(x["text"]), source_mentions=s, target_mentions=t,
                         trigger_terms=cues, readout_hints=sorted(set(CUES) & set(cues))))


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


# A matched clause must link both endpoints to the measured readout.
_T = r"(?:the )?(?:endogenous |human |basal |cloned |proximal |cellular |steady[- ]state )?"
_R = r"(?:gene expression|mRNA (?:expression|levels?)|mRNA|expression|transcription|promoter activity|promoter|reporter activity)"
_OBJ = rf"{_T}(?:# (?:gene )?{_R}|{_R} of (?:the )?#(?: gene)?)"
_ADV = r"(?:(?:directly|also|strongly|significantly|markedly|positively|negatively|specifically|potently|selectively|transcriptionally|dramatically|effectively|efficiently|synergistically|differentially|in turn|can|could|both|partially) ){0,3}"
_V = r"(?:activat|transactivat|induc|increas|enhanc|stimulat|promot|up[- ]?regulat|repress|inhibit|decreas|down[- ]?regulat|suppress|reduc|regulat|modulat|control|silenc|attenuat|block|affect)"
_VERB = _V + r"(?:e|es|ed|s|led|l?ing)?"
_NOUN = r"(?:activation|transactivation|induction|repression|inhibition|suppression|regulation|up[- ]?regulation|down[- ]?regulation|stimulation|enhancement|control)"
_COP = r"(?:(?:is|are|was|were|has been|had been|can be|could be|has been shown to be) )?"
_LOSS = r"(?:knock[- ]?down|depletion|silencing|loss|inactivation|knockout|inhibition|suppression|ablation|down[- ]?regulation)"
_GAIN = r"(?:forced expression|ectopic expression|over[- ]?expression|re[- ]?expression|induction|activation)"
_CHANGE = rf"(?:{_LOSS}|{_GAIN})"
_RULE_TEXT = {
    "expression_denial": [
        rf"@ (?:does|did|do) not {_ADV}(?:regulate|control|modulate) {_OBJ}",
        rf"{_OBJ} {_COP}not {_ADV}(?:regulated|controlled|modulated) by @",
        r"# (?:is|was) not a transcriptional target of @",
    ],
    "expression_response": [
        rf"(?:{_CHANGE} of (?:wild-type )?@|@ {_CHANGE}) {_ADV}(?:{_VERB}|(?:led|leads|resulted|results) (?:in|to) (?:an? )?(?:increase|decrease|reduction|change) in) {_OBJ}",
        rf"{_OBJ} {_COP}{_ADV}{_VERB} (?:by|after|following|upon|in response to) {_CHANGE} of @",
    ],
    "expression_clause": [
        rf"@ (?:is able to |was shown to |has been shown to |acts to |can also )?{_ADV}{_VERB} {_OBJ}",
        rf"{_OBJ} {_COP}{_ADV}{_VERB} by (?:the transcription factor )?@",
        rf"{_NOUN} of {_OBJ} by @",
        rf"@[- ](?:dependent |mediated |induced ){_NOUN} of {_OBJ}",
        rf"@ (?:is|was|acts as|functions as) (?:an? |the )?(?:direct |potent |positive |negative |transcriptional |key |major )*(?:regulator|activator|repressor|inducer|inhibitor) of {_OBJ}",
        rf"@ (?:is|was) (?:required|essential|necessary|critical) for {_OBJ}",
        rf"{_OBJ} (?:is |was )?(?:dependent on|depends on|requires) @",
        r"# (?:gene )?(?:is|was|has been identified as) (?:an? |the )?(?:novel |direct |downstream |transcriptional |target )*(?:transcriptional target|target gene) of @",
        r"@ (?:directly )?(?:transactivates?|transactivated|transcriptionally (?:regulates?|regulated|activates?|activated|represses|repressed)) (?:the )?#(?: gene)?",
        r"@ (?:directly )?(?:up|down)[- ]?regulat(?:es?|ed) (?:the )?# gene",
    ],
    "transcription_target": [
        r"# (?:gene )?(?:is|was|has been identified as) (?:an? |the )?(?:novel |new |direct |downstream |bona fide )*target of (?:the transcription factor )?@",
        r"# (?:is|was) (?:directly )?(?:transactivated|transcriptionally regulated|transcriptionally activated|transcriptionally repressed) by @",
        rf"@[- ](?:dependent|mediated|induced|stimulated|regulated) {_OBJ}",
        rf"@ (?:is|was|acts as|functions as) (?:an? |the )?(?:direct |potent |positive |negative |key |major )*transcriptional (?:regulator|activator|repressor) of (?:the )?#",
        rf"@ (?:binds to|bound to) (?:the )?# (?:gene )?promoter and {_ADV}{_VERB} (?:its |the )?(?:transcription|expression|activity)",
        rf"@ (?:directly )?(?:regulates|modulates|controls|activates|inhibits|represses|stimulates) (?:the )?(?:transcriptional |promoter )?activity of (?:the )?# (?:gene )?promoter",
        rf"@ (?:expression |overexpression )?(?:leads? to|led to|results? in|resulted in) (?:a |an )?(?:significant |marked |strong )?(?:increase|decrease|reduction|induction|up[- ]?regulation|down[- ]?regulation) (?:of|in) {_OBJ}",
        rf"{_OBJ} (?:is |was )?(?:increased|decreased|induced|reduced|suppressed|up[- ]?regulated|down[- ]?regulated) (?:following|after|upon|by) @ (?:knockdown|silencing|overexpression|depletion|inhibition)",
    ],
    "expression_shorthand": [
        rf"@ {_ADV}(?:regulat(?:es?|ed)|repress(?:es|ed)?|up[- ]?regulat(?:es?|ed)|down[- ]?regulat(?:es?|ed)|induc(?:es?|ed)|suppress(?:es|ed)?) (?:the )?#",
        rf"# {_COP}{_ADV}(?:up[- ]?regulated|down[- ]?regulated|repressed|regulated|induced) by @",
        rf"@[- ](?:dependent |mediated |induced )?{_NOUN} of (?:the )?#",
        rf"# {_NOUN} by @",
        rf"@[- ](?:regulated|induced|dependent|responsive|target) genes? (?:such as |including )?#",
        rf"@ (?:is involved in|plays a (?:critical|key|central) role in|participates in) (?:the )?(?:regulating|regulation of|control of) {_OBJ}",
        r"# as a (?:novel |direct |transcriptional |downstream )*target (?:gene )?of @",
        rf"@ (?:can |could |to )?trans-?activat(?:es?|ed) (?:the )?#",
    ],
    "directional_denial": [
        rf"@ (?:was|is) (?:unable|not able) to (?:regulate|activate|induce|repress|inhibit) {_OBJ}",
        rf"@ (?:is|was) not (?:necessary|required|essential) for {_OBJ}",
        rf"{_OBJ} (?:was|is) not (?:affected|influenced|altered) by @",
        rf"@ (?:does|did) not (?:affect|alter|influence) {_OBJ}",
        rf"@ (?:does|did|do) not {_ADV}(?:activate|inhibit|stimulate|induce|repress|up[- ]?regulate|down[- ]?regulate) {_OBJ}",
        rf"{_OBJ} {_COP}not (?:activated|inhibited|induced|repressed|stimulated) by @",
        rf"{_OBJ} {_COP}not (?:dependent on @|@-dependent)",
    ],
    "modification_denial": [
        r"@ (?:does|did|do) not (?:directly )?(?:phosphorylate|acetylate|ubiquitinate|methylate) #",
        r"# (?:is|was|were) not (?:phosphorylated|acetylated|ubiquitinated|methylated) by @",
    ],
    "activity_denial": [
        r"@ (?:does|did) not (?:inhibit|activate|regulate|affect) # (?:binding|phosphorylation|degradation|activation|localization|transactivation)",
        r"@ (?:has|had) no effect on (?:the )?(?:activity of #|# (?:kinase )?activity)",
        r"@ (?:does|did|do) not (?:directly )?(?:inhibit|activate|regulate) (?:the )?(?:activity of #|# (?:kinase )?activity)",
    ],
    "null_readout": [
        rf"{_OBJ} {_COP}(?:unaffected by|independent of) @",
        rf"@ (?:had|has|exerted) no (?:effect|influence|impact) on {_OBJ}",
        rf"(?:@|{_CHANGE} of @|@ {_CHANGE}) (?:failed to|did not|does not|could not) (?:significantly )?{_VERB} {_OBJ}",
        rf"(?:{_CHANGE} of @|@ {_CHANGE}) (?:had|has) no (?:significant )?effect on {_OBJ}",
        rf"{_OBJ} {_COP}(?:not (?:significantly )?{_VERB}|unaffected|unchanged) (?:by|after|following) @",
    ],
    "binding_denial": [
        r"@ (?:cannot|could not|was unable to) (?:bind to|bind|interact with|associate with) (?:the )?#",
        r"# (?:was|is) not bound by @",
        r"@ (?:does|did|do) not (?:directly )?(?:bind to|bind|interact with|associate with) (?:the )?#",
        r"@ (?:failed|fails) to (?:bind to|bind|interact with|associate with) (?:the )?#",
    ],
    "binding": [
        rf"@ {_ADV}(?:binds?|bound|interacts?|interacted|associates?|associated) (?:directly )?(?:to |with )?(?:the )?#",
        r"(?:interaction|association|complex formation) between @ and #",
    ],
    "modification": [
        rf"@ {_ADV}(?:phosphorylat|dephosphorylat|acetylat|ubiquitinat|methylat|sumoylat)(?:e|es|ed) #",
        rf"# {_COP}{_ADV}(?:phosphorylated|dephosphorylated|acetylated|ubiquitinated|methylated) by @",
        r"(?:phosphorylation|acetylation|ubiquitination|methylation) of # by @",
    ],
    "activity": [
        rf"@ {_ADV}{_VERB} (?:the )?(?:activity of #|# (?:kinase |enzymatic )?activity)",
        rf"@ {_ADV}(?:activates?|activated|inhibits?|inhibited) #",
    ],
}
_CLAUSES = {kind: re.compile(r"(?<![\w-])(?:" + "|".join(patterns) + r")(?![\w-])", re.I)
            for kind, patterns in _RULE_TEXT.items()}
_TG = {"regulates_expression_of", RELATIONS["tg"]}
_BLOCK = re.compile(
    rf"(?:\b(?:mutant|mutated|truncated|dominant[- ]negative|without|neither|not|no|whether|"
    rf"fails? to|failed to|unable to|cannot|may|might|could|if|inability of|lack of|"
    rf"{_CHANGE} of|expression of|absence of|independent of|inhibition of)\s+)"
    rf"(?:\w+ ){{0,2}}$", re.I
)


def clause_findings(hit):
    """Keep scoped observations distinct from judgments about the graph predicate."""
    text = hit["passage"]
    if "@" in text or "#" in text or "?" in text:
        return
    seen = set()
    for source in hit["source_mentions"]:
        for target in hit["target_mentions"]:
            if source.casefold() == target.casefold():
                continue
            tagged = text
            for name, mark in sorted([(source, "@"), (target, "#")], key=lambda x: -len(x[0])):
                tagged = re.sub(r"(?<![\w-])" + re.escape(name) + r"(?![\w-])", mark, tagged)
            for kind, pattern in _CLAUSES.items():
                for m in pattern.finditer(tagged):
                    before, after = tagged[:m.start()], tagged[m.end():]
                    if (before.endswith("/") or after.startswith("/") or
                            re.search(r"(?:binding|recruitment|occupancy|interaction|methylation|acetylation|association|phosphorylation|binding of [^,;.]{1,50}|recruitment of [^,;.]{1,50}) (?:at|to|with|on|of) (?:the )?$", before, re.I)):
                        continue
                    if kind == "expression_shorthand":
                        if hit.get("predicate") not in _TG or hit.get("origin") == "corpus_search":
                            continue
                        if ("# transactivation by" in m.group().lower() or
                                re.match(r" (?:transactivation|translocation|acetylation|complex)\b", after, re.I)):
                            continue
                        if re.match(r"[- /]?(?:mediated|dependent|induced|signaling|activity|pathway|protein|activation|degradation|stability|phosphorylation|binding|secretion|transport|localization|production|function|signalling)\b", after, re.I):
                            continue
                        if not re.search(r"transcript|promoter|expression|mRNA|target genes?|trans-?activat", text, re.I):
                            continue
                        if SPECULATIVE.search(text) or re.search(r"\b(?:no|not|neither|failed)\b", text, re.I):
                            continue
                    if kind == "transcription_target" and re.search(r"\btarget of\b", m.group(), re.I):
                        if not re.search(r"transcript|promoter|expression|mRNA", text, re.I):
                            continue
                    if kind == "null_readout" and any((k, m.group().replace("@", source).replace("#", target)) in seen
                                                      for k in ("expression_denial", "directional_denial")):
                        continue
                    if _BLOCK.search(before) or re.match(
                        r" (?:mutants?|alone|variants?|deficiency|inhibitors?|binding sites?|inhibition|knockdown|silencing|depletion|activation|promoter|receptor)\b", after, re.I
                    ):
                        continue
                    if kind == "expression_denial" and (
                        SPECULATIVE.search(text) or re.match(r" (?:initiation|elongation|directly|only)\b", after, re.I)
                    ):
                        continue
                    if kind in ("binding", "binding_denial") and re.match(r" (?:gene )?(?:promoter|enhancer|DNA|mRNA)\b", after, re.I):
                        continue
                    if kind in ("activity", "binding", "binding_denial") and re.match(
                        r" (?:gene )?(?:expression|transcription|phosphorylation|activity)\b", after, re.I
                    ):
                        continue
                    trigger = m.group().replace("@", source).replace("#", target)
                    if kind == "expression_shorthand" and seen:
                        continue
                    if trigger not in text or (kind, trigger) in seen:
                        continue
                    seen.add((kind, trigger))
                    sign = "unknown"
                    if kind in ("expression_clause", "expression_shorthand", "transcription_target"):
                        positive = re.search(r"\b(?:positiv|induc|increas|transactiv|activat|promot(?:e[ds]|ing)|up[- ]?regulat|stimulat|enhanc)", m.group(), re.I)
                        negative = re.search(r"\b(?:negativ|inhibit|repress|suppress|down[- ]?regulat|decreas|reduc|silenc)", m.group(), re.I)
                        if bool(positive) != bool(negative):
                            sign = "positive" if positive else "negative"
                    yield dict(method=kind, subject=source, object=target, trigger=trigger,
                               biological_sign=sign, scope="reported_experiment")


def expression_support(observations, reason):
    for obs in observations:
        if METHOD_STANCE.get(obs["method"]) == "supports":
            return dict(obs, stance="supports", readout="expression"), None
    return None, reason


def decide(pair, hit, links, observations=None):
    text = hit["passage"]
    if OTHER.search(text) and not HUMAN.search(text):
        return None, "nonhuman_passage"
    if any(re.fullmatch(r"RAPA|LPS|DMSO|siRNA|RT-PCR", name, re.I)
           for name in hit["source_mentions"] + hit["target_mentions"]):
        return None, "ambiguous_reagent_alias"
    if pair.get("origin") == "corpus_search":
        # Family names do not uniquely identify a single subunit.
        aliases = hit["source_mentions"] + hit["target_mentions"]
        if any(re.fullmatch(r"NF[- ]?kappaB|NF[- ]?\u03baB|AP-1|STAT5|VEGF", a, re.I) for a in aliases):
            return None, "ambiguous_family_alias"
        if any(re.search(r"\w/" + re.escape(a) + r"\b", text) for a in aliases):
            return None, "possible_fusion_or_complex"
    if pair["predicate"] in _TG:
        if observations is None:
            observations = list(clause_findings(hit))
        for obs in observations:
            if obs["method"] == "expression_denial":
                return dict(obs, stance="contradicts", readout="expression"), None
    if UNCERTAIN.search(text):
        return None, "uncertain_statement"
    if pair["predicate"] in _TG:
        for source, target, trigger in expression_denials(text):
            if source in hit["source_mentions"] and target in hit["target_mentions"]:
                return dict(method="explicit_expression_denial", stance="contradicts",
                            subject=source, object=target, trigger=trigger,
                            biological_sign="unknown", readout="expression",
                            scope="reported_experiment"), None
        if re.search(r"\b(?:no|not|neither|failed)\b", text, re.I):
            return expression_support(observations, "no_matched_expression_denial")
        for source in hit["source_mentions"]:
            for target in hit["target_mentions"]:
                if SPECULATIVE.search(text) or source == target:
                    continue
                promoter = (r"(?<![\w-])" + re.escape(source) + r" binds to [^,;.]{1,140}\b" +
                            re.escape(target) + r" (?:\w+ )?promoter, (stimulating|repressing) " +
                            re.escape(target) + r" expression\b")
                m = re.search(promoter, text, re.I)
                if m:
                    return dict(method="promoter_expression", stance="supports", subject=source,
                                object=target, trigger=m.group(),
                                biological_sign="positive" if m[1].lower() == "stimulating" else "negative"), None
                pattern = (r"(?<![\w-])" + re.escape(target) +
                           r" (?:is|was) a (?:direct transcriptional|downstream) target of " +
                           re.escape(source) + r"(?![\w-])")
                m = re.search(pattern, text, re.I)
                if m and re.search(r"\b(?:expression|transcription|promoter)\b", text, re.I):
                    return dict(method="expression_target", stance="supports", subject=source,
                                object=target, trigger=m.group(), biological_sign="unknown"), None
        for p in propositions(hit):
            kind = p["observed_relation"]
            if kind.endswith("expression"):
                return (
                    dict(
                        method="directional_expression", stance="supports",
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
        return expression_support(observations, "no_directional_expression")
    if pair["predicate"] == "member_of_pathway":
        for source in hit["source_mentions"]:
            for target in hit["target_mentions"]:
                if SPECULATIVE.search(text) or len(target) < 5 or target.startswith("R-HSA-"):
                    continue
                membership = (r"(?<![\w-])" + re.escape(source) +
                              r" (?:is (?:a member|a component|part) of|participates in) (?:the )?" +
                              re.escape(target) + r"(?![\w-])")
                m = re.search(membership, text, re.I)
                if m and not DENIAL.search(text):
                    return dict(method="explicit_membership", stance="supports",
                                subject=source, object=target, trigger=m.group(),
                                biological_sign="not_applicable"), None
                pattern = (r"(?<![\w-])" + re.escape(source) +
                           r" (?:is not (?:a member|a component|part) of|does not participate in) (?:the )?" +
                           re.escape(target) + r"(?![\w-])")
                m = re.search(pattern, text, re.I)
                if m:
                    return dict(method="explicit_membership_denial", stance="contradicts",
                                subject=source, object=target, trigger=m.group(),
                                biological_sign="not_applicable", scope="reported_experiment"), None
        if re.search(r"\b(?:no|not|neither|failed)\b", text, re.I):
            return None, "no_matched_membership_denial"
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
                method="reaction_link_with_text", stance="supports",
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
    ) as dst, gzip.open(out / "decisions.jsonl.gz", "xt", encoding="utf8") as log, gzip.open(
        out / "observations.jsonl.gz", "xt", encoding="utf8"
    ) as observations:
        for pair in json_records(src / "pairs.jsonl.gz"):
            k = pair["edge_id"], pair["pmid"]
            pub = pubs[k[1]]
            counts[pair.get("origin", "citation") + "_pairs"] += 1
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
                observed = list(clause_findings(h)) if pair["predicate"] != "member_of_pathway" else []
                proof, reason = decide(pair, h, links.get(k), observed)
                for obs in observed:
                    if obs["method"] in METHOD_STANCE and proof:
                        continue
                    kind = obs["method"]
                    interpretation = ("specific_denial" if kind.endswith("_denial")
                                      else "null_result" if kind == "null_readout"
                                      else "reported_effect")
                    observation = dict(record, **obs, interpretation=interpretation, passage=h["passage"], passage_id=h["passage_id"],
                                       passage_sha256=h["passage_sha256"], origin=pair.get("origin", "citation"),
                                       context=pub["context_mentions"], scoring=False,
                                       observation_id="OBS:" + sha(h["claim_id"] + encode(obs)))
                    observations.write(encode(observation) + "\n")
                    counts["observations"] += 1
                    counts["observation_" + interpretation] += 1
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
                    counts["passages_" + proof["stance"]] += 1
                decisions[h["claim_id"]] = reason or proof["stance"]
            if selected:
                counts["included"] += 1
                for stance in STANCES:
                    proofs = [p for p in selected if p["stance"] == stance]
                    if not proofs:
                        continue
                    counts[stance] += 1
                    counts[proofs[0]["method"]] += 1
                    record.update(
                        claim_id="AUTO:" + sha("|".join((*k, stance))),
                        origin=pair.get("origin", "citation"),
                        doi=pub["doi"], mentions=pub["context_mentions"],
                        stance=stance, proofs=proofs,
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
                        origin=pair.get("origin", "citation"),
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
    counts["assertions"] = counts["supports"] + counts["contradicts"]
    if counts["passages_supports"] + counts["passages_contradicts"] > counts["sentences"]:
        raise ValueError("A candidate passage was counted more than once")
    (out / "summary.json").write_text(json.dumps(counts, indent=2), encoding="utf8")
    print(counts)


def normalize(name):
    return re.sub(r"[^a-z0-9]", "", name.lower())


PANEL_CELL = re.compile(r"\b(?:K[- ]?562|Hep[- ]?G2|Jurkat|RPE[- ]?1)\b", re.I)
RESTRICTED_STATE = re.compile(
    r"\b(?:mutants?|mutated|dominant[- ]negative|loss[- ]of[- ]function|"
    r"gain[- ]of[- ]function|[A-Za-z0-9]+[- ](?:deficient|null) cells?|"
    r"drug[- ]resistant|serum[- ]starved|serum deprivation|under hypoxic conditions|"
    r"upon differentiation|after differentiation|differentiated cells?)\b", re.I
)
EXPOSURE = re.compile(
    r"\b(?:treat(?:ed|ment|ments)|pre[- ]?treated|exposed to|stimulation with|"
    r"after stimulation|in response to (?:TNF|IFN|IL[- ]?\d+|LPS|TGF|EGF)|"
    r"(?:TNF|IFN|LPS|PMA|TGF|EGF)(?:[- ]?(?:alpha|beta|gamma))?[- ](?:induced|stimulated)|"
    r"dexamethasone|doxorubicin|cisplatin|tamoxifen|rapamycin|doxycycline|"
    r"UV[- ]?(?:irradiation|exposure)|heat shock)\b", re.I
)
CELL_LIMIT = re.compile(
    r"\b(?:only in|restricted to|specific to|exclusively in|cell[- ](?:line|type)[- ]"
    r"(?:dependent|specific)|but not in|in contrast to)\b", re.I
)


def passage_scope(text, context, stance):
    """Classify the actual cited passage. A mention elsewhere cannot rescue it."""
    panel_cells = {normalize(x) for x in PANEL_CELL.findall(text)}
    target = normalize(context) in panel_cells
    if OTHER.search(text) and not HUMAN.search(text):
        return "nonhuman_passage"
    if TREATMENT.search(text) or EXPOSURE.search(text):
        return "treatment_specific_passage"
    if RESTRICTED_STATE.search(text):
        return "restricted_experimental_state"
    if panel_cells and not target:
        return "different_panel_cell"
    if CELL_LIMIT.search(text) and (not target or len(panel_cells) > 1 or
                                    re.search(r"\b(?:but not in|in contrast to)\b", text, re.I)):
        return "restricted_cell_context"
    if target:
        if stance == "contradicts" and len(panel_cells) > 1:
            return "ambiguous_denial_context"
        return "target_mentioned"
    if stance == "contradicts":
        return "denial_outside_target_context"
    return "transferable_prior"


def eligible(path, policy, context):
    refs = policy["direct_references"]
    bad = {str(v["pmid"]) for v in refs if v.get("pmid")}
    dois = {v["doi"].lower() for v in refs if v.get("doi")}
    audit = []
    accepted = []
    ledger = list(json_records(path))
    denials = {(q["edge_id"], q["pmid"]) for q in ledger if q["stance"] == "contradicts"}
    for q in ledger:
        reason = None
        fields = q["mentions"]
        cells = {normalize(x) for x in fields["cell"]}
        match = normalize(context) in cells
        proofs = q["proofs"]
        if not proofs or any(sha(p["passage"]) != p["passage_sha256"] for p in proofs):
            raise ValueError(q["claim_id"])
        stance = q["stance"]
        if stance not in STANCES or any(
            p["stance"] != stance or METHOD_STANCE.get(p["method"]) != stance for p in proofs
        ):
            raise ValueError(f"Invalid or inconsistent stance for {q['claim_id']}")
        scopes = [passage_scope(p["passage"], context, stance) for p in proofs]
        if (q["edge_id"], q["pmid"]) in denials and stance == "supports":
            scopes = ["context_dependent_conflict" if x == "transferable_prior" else x for x in scopes]
        selected = next((scopes.index(x) for x in ("target_mentioned", "transferable_prior")
                         if x in scopes), 0)
        p, scope = proofs[selected], scopes[selected]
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
        elif scope not in ("target_mentioned", "transferable_prior"):
            reason = scope
        row = dict(
            original_edge_id=q["edge_id"],
            evidence_id=q["evidence_ids"][0],
            pmid=q["pmid"],
            claim_id=q["claim_id"],
            source_id=q["source_id"],
            target_id=q["target_id"],
            predicate=q["predicate"],
            method=p["method"],
            stance=stance,
            biological_sign=p["biological_sign"],
            context=dict(
                target=context,
                mentions=fields,
                scope=scope,
                publication_mentions_target=match,
                passage_decisions={p["passage_id"]: status for p, status in zip(proofs, scopes)},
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
    """Group passages by relationship, PMID and stance. Keep separate readout observations."""
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp) / "screen"
        expected_pairs = extract(folder)
        write_assertions(folder, args.out, expected_pairs)


def edge_identity(source, predicate, target):
    if predicate == "functional_association" and target < source:
        source, target = target, source
    payload = json.dumps(
        [source, predicate, target], ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    return "EDGE:" + hashlib.sha256(payload.encode()).hexdigest()[:32]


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
        stance = claim["stance"]
        if stance not in STANCES:
            raise ValueError(f"Invalid evidence stance: {stance}")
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
        "automatic_assertions": source_path(args.assertions, ASSERTIONS),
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
    accepted, audit = eligible(paths["automatic_assertions"], read_json(paths["policy"]), args.context)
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
        "automatic_claim_records": len(audit),
        "eligible_claim_records": len(accepted),
        "eligible_by_stance": {k: sum(r["stance"] == k for r in accepted) for k in STANCES},
        "eligible_by_scope": dict(Counter(r["context"]["scope"] for r in accepted)),
        "exclusion_reasons": dict(Counter(r["exclusion_reason"] for r in audit if not r["eligible"])),
        "nonzero_scores": {key: int((frame.evidence_score != 0).sum()) for key, frame in frames.items()},
    }
    report = dict(
        schema="perttrace.automatic_priors.v1",
        context=args.context,
        num_features=len(features),
        num_concepts=nconcepts,
        num_genes=len(genes),
        num_unique_gene_nodes=measured.node_id.nunique(),
        num_pathways=len(pathways),
        edges={key: len(frame) for key, frame in frames.items()},
        evidence_coverage=coverage,
        expression_prepared=False,
        edge_evidence_policy=(
            "Rule-based literature priors. Transfer support with unspecified species or context. "
            "Prefer a matched passage. Exclude other panel cells, explicit state restrictions, "
            "and unlocalized support with a conflicting denial in the same publication. "
            "Exclude benchmark publications, nonhuman-only records and treatment-specific spans. "
            "Require target context in explicit denials. "
            "Count distinct PMIDs per edge and stance, omitting conflicting PMIDs."
        ),
        graph_policy={
            "gg": "undirected biological association; two computational arcs",
            "tg": "TF-to-target expression candidates",
            "gp": "gene-to-pathway membership",
            "pp": "parent-to-child; reverse of frozen child-to-parent card",
        },
        sources={key: fingerprint(path) for key, path in paths.items()},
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
    edge.add_argument("--assertions", type=Path, help="Assertion ledger from extract-edges.")
    edge.add_argument("--context", default="K562", choices=["K562", "RPE1", "Jurkat", "HepG2"])
    edge.set_defaults(run=compile_edges)
    args = parser.parse_args(argv)
    args.run(args)


if __name__ == "__main__":
    main()

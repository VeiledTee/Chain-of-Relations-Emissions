#!/usr/bin/env python3
"""Is each question's gold answer entity even present in our local Freebase?

A read-only diagnostic (2026-11-04). For every WebQSP and
CWQ question it recovers the gold answer MIDs from the evaluation data and
checks them against the SAME local Virtuoso Freebase endpoint the experiments
query (`chain_of_relations/kg_backend/freebase/db_func.py`, default
http://127.0.0.1:8890/sparql, IRI `http://rdf.freebase.com/ns/<mid>`). No name
matching and no external Freebase source.

Gold sources (the scorer's own):
    webqsp  datasets/webqsp/webqsp_official_gold.json, every official parse
            (`answer_argument` of `answer_type == "Entity"` answers)
    cwq     datasets/cwq/cwq.json `answer[].id`

Presence of one MID (headline = `in_any_triple`):
    in_any_triple   subject OR object of >= 1 triple (agents traverse head and
                    tail edges, so this is "reachable at all")
    as_subject      subject of >= 1 triple
    as_object       object of >= 1 triple
    has_name        has a `ns:type.object.name` literal (what kg:id2name reads;
                    the scorer matches names, so a nameless MID cannot be
                    scored correct)

Per question:
    gold_category   entity | mixed_entity_value | value_only | empty_gold | id_missing
                    (value_only / empty_gold / id_missing have no recoverable
                    gold MID and are reported separately, never as "absent")
    n_gold_entities distinct gold MIDs, union over parses
    n_present ...   how many of them are present under each definition
    any_gold_present          >= 1 gold MID present (union)
    all_gold_present          WebQSP: some parse has ALL of its entity answers
                              present (matches best-over-parses scoring);
                              CWQ: all gold MIDs present
    all_gold_present_union    every MID in the union present

Usage (needs the local Virtuoso endpoint; well under a minute):

    python scripts/build_gold_entity_presence.py \
        --out results/tables/correctness_coverage/gold_entity_presence.csv

    FREEBASE_SPARQL_ENDPOINT overrides http://127.0.0.1:8890/sparql
"""

import argparse
import csv
import json
import os
import re
import sys
import urllib.parse
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NS = "http://rdf.freebase.com/ns/"
TIMEOUT_S = 120
BATCH = 200
MID_RE = re.compile(r"^[mg]\.[0-9a-z_]+$")

WEBQSP_GOLD = os.path.join(ROOT, "datasets", "webqsp", "webqsp_official_gold.json")
CWQ_GOLD = os.path.join(ROOT, "datasets", "cwq", "cwq.json")

ENTITY, MIXED, VALUE_ONLY, EMPTY_GOLD, ID_MISSING = (
	"entity", "mixed_entity_value", "value_only", "empty_gold", "id_missing")
NO_ENTITY_CATEGORIES = (VALUE_ONLY, EMPTY_GOLD, ID_MISSING)
FLAGS = ("in_any_triple", "as_subject", "as_object", "has_name")
FIELDS = ("question_id", "dataset", "gold_category", "n_parses", "n_gold_entities",
          "n_non_entity_gold", "n_present", "n_present_as_subject", "n_present_as_object",
          "n_with_name", "any_gold_present", "all_gold_present", "all_gold_present_union",
          "any_gold_named", "empty_or_unrecoverable_gold")

#: one SELECT per flag; {values} is a VALUES block of ns: IRIs
QUERIES = {
	"as_subject": "SELECT DISTINCT ?e WHERE {{ VALUES ?e {{ {values} }} FILTER EXISTS {{ ?e ?p ?o }} }}",
	"as_object": "SELECT DISTINCT ?e WHERE {{ VALUES ?e {{ {values} }} FILTER EXISTS {{ ?s ?p ?e }} }}",
	"has_name": ("SELECT DISTINCT ?e WHERE {{ VALUES ?e {{ {values} }} FILTER EXISTS "
	             "{{ ?e <http://rdf.freebase.com/ns/type.object.name> ?n }} }}"),
}


# ------------------------------------------------------------------ gold sets

def webqsp_gold(path=WEBQSP_GOLD):
	"""question_id -> {"parses": [set(MID)], "n_values": int, "n_bad": int}."""
	with open(path) as f:
		questions = json.load(f)["questions"]
	out = {}
	for qid, q in questions.items():
		parses, n_values, n_bad = [], 0, 0
		for parse in q["parses"]:
			mids = set()
			for a in parse["answers"]:
				arg = str(a.get("answer_argument") or "").strip()
				if a.get("answer_type") == "Entity" and MID_RE.match(arg):
					mids.add(arg)
				elif a.get("answer_type") == "Entity":
					n_bad += 1
				else:
					n_values += 1
			parses.append(mids)
		out[qid] = {"parses": parses, "n_values": n_values, "n_bad": n_bad,
		            "n_answers": sum(len(p["answers"]) for p in q["parses"])}
	return out


def cwq_gold(path=CWQ_GOLD):
	"""Same shape as webqsp_gold; CWQ has one answer list per question."""
	with open(path) as f:
		data = json.load(f)
	out = {}
	for q in data:
		mids, n_bad = set(), 0
		for a in q["answer"]:
			ident = str(a.get("id") or "").strip()
			if MID_RE.match(ident):
				mids.add(ident)
			else:
				n_bad += 1
		if q["id"] in out:
			raise SystemExit(f"duplicate CWQ id {q['id']}")
		out[q["id"]] = {"parses": [mids], "n_values": 0, "n_bad": n_bad,
		                "n_answers": len(q["answer"])}
	return out


def category(g):
	"""gold_category for one question's gold record."""
	union = set().union(*g["parses"]) if g["parses"] else set()
	if g["n_answers"] == 0:
		return EMPTY_GOLD
	if union and (g["n_values"] or g["n_bad"]):
		return MIXED
	if union:
		return ENTITY
	if g["n_bad"]:
		return ID_MISSING
	return VALUE_ONLY


def question_row(qid, dataset, g, present):
	"""Per-question row; `present` maps flag -> set of MIDs present under it."""
	cat = category(g)
	union = set().union(*g["parses"]) if g["parses"] else set()
	hit = present["in_any_triple"]
	entity_parses = [p for p in g["parses"] if p]
	none = cat in NO_ENTITY_CATEGORIES
	return {
		"question_id": qid, "dataset": dataset, "gold_category": cat,
		"n_parses": len(g["parses"]), "n_gold_entities": len(union),
		"n_non_entity_gold": g["n_values"] + g["n_bad"],
		"n_present": len(union & hit),
		"n_present_as_subject": len(union & present["as_subject"]),
		"n_present_as_object": len(union & present["as_object"]),
		"n_with_name": len(union & present["has_name"]),
		"any_gold_present": None if none else bool(union & hit),
		"all_gold_present": None if none else any(p <= hit for p in entity_parses),
		"all_gold_present_union": None if none else union <= hit,
		"any_gold_named": None if none else bool(union & hit & present["has_name"]),
		"empty_or_unrecoverable_gold": none,
	}


# ------------------------------------------------------------------ endpoint

def sparql_values(endpoint, query):
	"""Values of the first SELECT variable; raises on any failure or partial result."""
	data = urllib.parse.urlencode({"query": query, "format": "application/sparql-results+json",
	                               "timeout": str(TIMEOUT_S * 1000)}).encode()
	request = urllib.request.Request(endpoint, data=data,
	                                 headers={"Accept": "application/sparql-results+json"})
	with urllib.request.urlopen(request, timeout=TIMEOUT_S + 15) as response:
		state = response.headers.get("X-SQL-State", "")
		if state and state != "00000":
			raise RuntimeError(f"partial result (X-SQL-State {state})")
		payload = json.load(response)
	var = payload["head"]["vars"][0]
	out = set()
	for binding in payload["results"]["bindings"]:
		value = binding[var]["value"]
		if not value.startswith(NS):
			raise RuntimeError(f"unexpected binding {value!r}")
		out.add(value[len(NS):])
	return out


def check_mids(endpoint, mids):
	"""flag -> set of MIDs present. Every MID must already match MID_RE."""
	mids = sorted(mids)
	present = {flag: set() for flag in FLAGS}
	for i in range(0, len(mids), BATCH):
		chunk = mids[i:i + BATCH]
		values = " ".join(f"<{NS}{m}>" for m in chunk)
		for flag, template in QUERIES.items():
			found = sparql_values(endpoint, template.format(values=values))
			if not found <= set(chunk):
				raise RuntimeError("endpoint returned a MID that was not asked for")
			present[flag] |= found
	present["in_any_triple"] = present["as_subject"] | present["as_object"]
	return present


def summarise(rows):
	"""Per-dataset summary rows (headline definition = in_any_triple)."""
	out = []
	for dataset in sorted({r["dataset"] for r in rows}):
		rs = [r for r in rows if r["dataset"] == dataset]
		ok = [r for r in rs if not r["empty_or_unrecoverable_gold"]]
		n = len(ok)
		pct = lambda k: 100.0 * k / n if n else None  # noqa: E731
		all_p = sum(1 for r in ok if r["all_gold_present"])
		any_p = sum(1 for r in ok if r["any_gold_present"])
		out.append({
			"dataset": dataset, "n_questions": len(rs), "n_entity_gold": n,
			"n_empty_gold": sum(1 for r in rs if r["gold_category"] == EMPTY_GOLD),
			"n_value_only_gold": sum(1 for r in rs if r["gold_category"] == VALUE_ONLY),
			"n_id_missing_gold": sum(1 for r in rs if r["gold_category"] == ID_MISSING),
			"n_mixed_entity_value": sum(1 for r in rs if r["gold_category"] == MIXED),
			"pct_all_gold_present": pct(all_p),
			"pct_any_gold_present": pct(any_p),
			"pct_no_gold_present": pct(n - any_p),
			"n_all_gold_present": all_p, "n_any_gold_present": any_p, "n_no_gold_present": n - any_p,
			"pct_all_gold_present_union": pct(sum(1 for r in ok if r["all_gold_present_union"])),
			"pct_any_gold_named": pct(sum(1 for r in ok if r["any_gold_named"])),
		})
	return out


def main(argv=None):
	ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
	ap.add_argument("--out", required=True, help="per-question CSV")
	ap.add_argument("--endpoint", default=os.getenv("FREEBASE_SPARQL_ENDPOINT",
	                                                "http://127.0.0.1:8890/sparql"))
	args = ap.parse_args(argv)

	golds = {"webqsp": webqsp_gold(), "cwq": cwq_gold()}
	if len(golds["webqsp"]) != 1639 or len(golds["cwq"]) != 3520:
		raise SystemExit("unexpected question counts")
	mids = set()
	for g in golds.values():
		for rec in g.values():
			for p in rec["parses"]:
				mids |= p
	present = check_mids(args.endpoint, mids)
	print(f"{len(mids):,} distinct gold MIDs; present (any triple) {len(present['in_any_triple']):,}; "
	      f"as subject {len(present['as_subject']):,}; as object {len(present['as_object']):,}; "
	      f"named {len(present['has_name']):,}")

	rows = [question_row(qid, ds, rec, present)
	        for ds in ("webqsp", "cwq") for qid, rec in sorted(golds[ds].items())]
	os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
	with open(args.out, "w", newline="") as f:
		w = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
		w.writeheader()
		for r in rows:
			w.writerow({k: ("" if r[k] is None else r[k]) for k in FIELDS})
	summary = summarise(rows)
	spath = os.path.splitext(args.out)[0] + "_summary.csv"
	with open(spath, "w", newline="") as f:
		w = csv.DictWriter(f, fieldnames=list(summary[0]), lineterminator="\n")
		w.writeheader()
		w.writerows(summary)
	for s in summary:
		print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in s.items()})
	print(f"wrote {args.out} and {spath}")
	return 0


if __name__ == "__main__":
	sys.exit(main())

#!/usr/bin/env python3
# -*- encoding: utf-8 -*-
"""
@File    :   run.py
@Time    :   2026/03/26 14:48:31
@Author  :   liuchenhui
@Contact :   liuchh9@mail2.sysu.edu.cn
@Desc    :   None
"""

import argparse
import json
import logging
import os
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from tqdm import tqdm

from chain_of_relations import energy_events


CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent

from chain_of_relations.schema import Entity
from chain_of_relations.kg_backend import get_backend


def str2bool(v):
	if isinstance(v, bool):
		return v
	v = str(v).lower().strip()
	if v in ("yes", "true", "t", "1", "y"):
		return True
	if v in ("no", "false", "f", "0", "n"):
		return False
	raise argparse.ArgumentTypeError(f"Invalid bool value: {v}")


def prepare_dataset(dataset_name: str) -> Tuple[List[Dict[str, Any]], Dict[str, str], str]:
	if dataset_name == "cwq":
		dataset_path = str(PROJECT_ROOT / "datasets" / "cwq" / "cwq.json")
		indicator = {
			"question_id": "id",
			"question": "question",
			"gold_answer": "answer",
			"topic_entity": "topic_entity",
		}
	elif dataset_name == "webqsp":
		dataset_path = str(PROJECT_ROOT / "datasets" / "webqsp" / "webqsp.json")
		indicator = {
			"question_id": "id",
			"question": "question",
			"gold_answer": "answer",
			"topic_entity": "topic_entity",
		}
	elif dataset_name == "qald10_en":
		dataset_path = str(PROJECT_ROOT / "datasets" / "qald10_en" / "qald10_en.json")
		indicator = {
			"question_id": "id",
			"question": "question",
			"gold_answer": "answer",
			"topic_entity": "topic_entity",
		}
	else:
		raise ValueError("dataset not found, choose from {cwq, webqsp, qald10_en}")

	with open(dataset_path, "r", encoding="utf-8") as f:
		datas = json.load(f)
	return datas, indicator, dataset_path


def validate_data_item(data: Dict[str, Any], indicator: Dict[str, str]) -> Tuple[bool, str]:
	for key in ("question_id", "question", "topic_entity"):
		field = indicator[key]
		if field not in data:
			return False, f"Missing field: {field}"

	topic_entity = data[indicator["topic_entity"]]
	if not isinstance(topic_entity, list) or len(topic_entity) == 0:
		return False, "topic_entity must be non-empty list"

	for entity in topic_entity:
		if not isinstance(entity, dict):
			return False, f"topic_entity item must be dict, got {type(entity)}"
		if "id" not in entity or "name" not in entity:
			return False, f"topic_entity item missing id/name: {entity}"

	return True, ""


def normalize_topic_entities(raw_topic_entity: List[Dict[str, Any]]) -> List[Entity]:
	topic_entities: List[Entity] = []
	for entity_info in raw_topic_entity:
		entity_id = entity_info.get("id", "")
		entity_name = entity_info.get("name", "")
		if entity_id and entity_name:
			topic_entities.append(Entity(id=entity_id, name=entity_name))
	return topic_entities


def normalize_results(results: Any) -> List[Dict[str, str]]:
	if isinstance(results, list):
		if len(results) == 0:
			return []
		if isinstance(results[0], dict):
			return results
		if isinstance(results[0], str):
			return [{"id": "", "name": item} for item in results if item]
	if isinstance(results, str):
		return [{"id": "", "name": results}] if results else []
	return []


def model_name_to_dirname(model_name: str, base_url: str = "") -> str:
	name = str(model_name or "").strip()
	if not name:
		return "unknown_model"
	parts = [part for part in name.split("/") if part.strip()]
	if not parts:
		return "unknown_model"
	dirname = parts[-1].strip()

	# Some gateways may append transient model suffixes (e.g. `_1`).
	# Normalize them to stable directory names for these base URLs.
	normalized_base_url = str(base_url or "").rstrip("/")
	normalize_dirname_base_urls = {
		"http://139.9.54.209:19999",  # Ctrl
		"https://api.tokenops.ai/v1",  # Quwan
	}
	if normalized_base_url in normalize_dirname_base_urls:
		ctrl_model_dirname_map = {
			"gpt-4.1-mini-2025-04-14_1": "gpt-4.1-mini",
			"gpt-5-mini-2025-08-07_1": "gpt-5-mini",
			"gpt-4.1-mini-2025-04-14": "gpt-4.1-mini",
			"gpt-5-mini-2025-08-07": "gpt-5-mini",
		}
		dirname = ctrl_model_dirname_map.get(dirname, dirname)

	return dirname


def append_jsonl(output_jsonl_file: str, item: Dict[str, Any]) -> None:
	output_dir = os.path.dirname(output_jsonl_file)
	if output_dir:
		os.makedirs(output_dir, exist_ok=True)
	with open(output_jsonl_file, "a", encoding="utf-8") as f:
		f.write(json.dumps(item, ensure_ascii=False) + "\n")


def save_detail_json(output_json_file: str, detail: Dict[str, Any]) -> None:
	output_dir = os.path.dirname(output_json_file)
	if output_dir:
		os.makedirs(output_dir, exist_ok=True)
	with open(output_json_file, "w", encoding="utf-8") as f:
		json.dump(detail, f, ensure_ascii=False, indent=2)


def count_done(output_jsonl_file: str) -> int:
	if not os.path.exists(output_jsonl_file):
		return 0
	with open(output_jsonl_file, "r", encoding="utf-8") as f:
		return sum(1 for _ in f)


#: param.json layout version. Files without it predate provenance recording.
PARAM_SCHEMA = 2
#: Arguments that select questions or presentation, not agent behaviour: a
#: resume may legitimately change them (e.g. extend --run_size).
NON_BEHAVIOURAL_ARGS = ("run_size", "question_id", "question_ids_file", "output_dir", "log_level",
                        "save_detail")


class ParamConflictError(RuntimeError):
	"""An output directory's param.json disagrees with the requested run."""


def _env_bool(name: str):
	value = os.getenv(name, "").strip().lower()
	return {"true": True, "false": False}.get(value)


def code_provenance() -> Dict[str, Any]:
	"""git commit + dirty state: handed down by measure_run, else detected."""
	commit = os.getenv("ENERGY_GIT_COMMIT", "") or energy_events.detect_git_commit()
	dirty = _env_bool("ENERGY_GIT_DIRTY") if os.getenv("ENERGY_GIT_DIRTY") else energy_events.detect_git_dirty()
	return {"git_commit": commit or None, "git_dirty": dirty}


def build_param_payload(args: argparse.Namespace, provenance: Dict[str, Any]) -> Dict[str, Any]:
	return {
		"param_schema": PARAM_SCHEMA,
		"argparse": vars(args),
		"environment": {
			"MODEL_NAME": os.getenv("MODEL_NAME"),
			"MODEL_REVISION": os.getenv("MODEL_REVISION") or None,
			"OPENAI_BASE_URL": os.getenv("OPENAI_BASE_URL") or None,
		},
		"provenance": dict(provenance),
	}


def param_conflicts(existing: Dict[str, Any], new: Dict[str, Any]) -> List[str]:
	"""Why a run described by `new` must not resume into `existing`'s directory."""
	if existing.get("param_schema") != PARAM_SCHEMA:
		return ["param.json predates provenance recording (no param_schema): its "
		        "model revision and code state are unknown"]
	problems = []
	old_args, new_args = existing.get("argparse", {}), new.get("argparse", {})
	for key in sorted(set(old_args) | set(new_args)):
		if key in NON_BEHAVIOURAL_ARGS:
			continue
		if old_args.get(key) != new_args.get(key):
			problems.append(f"{key}: {old_args.get(key)!r} -> {new_args.get(key)!r}")
	for key in ("MODEL_NAME", "MODEL_REVISION"):
		old_v, new_v = existing.get("environment", {}).get(key), new.get("environment", {}).get(key)
		if old_v != new_v:
			problems.append(f"{key}: {old_v!r} -> {new_v!r}")
	old_code, new_code = existing.get("provenance", {}), new.get("provenance", {})
	if old_code.get("git_commit") != new_code.get("git_commit"):
		problems.append(f"git_commit: {old_code.get('git_commit')!r} -> {new_code.get('git_commit')!r}")
	if old_code.get("git_dirty") is not False or new_code.get("git_dirty") is not False:
		problems.append("a dirty or unknown working tree cannot be resumed: the code that "
		                "produced the existing predictions is not identifiable")
	return problems


def save_or_check_param_json(output_dir: str, payload: Dict[str, Any]) -> Tuple[str, bool]:
	"""Write param.json for a fresh directory; verify it when resuming.

	A compatible resume leaves the original file untouched. An incompatible
	one raises ParamConflictError: stale parameters are never silently kept,
	and an existing record is never silently overwritten.
	"""
	os.makedirs(output_dir, exist_ok=True)
	param_json_file = os.path.join(output_dir, "param.json")
	if os.path.exists(param_json_file):
		with open(param_json_file, encoding="utf-8") as f:
			existing = json.load(f)
		problems = param_conflicts(existing, payload)
		if problems:
			raise ParamConflictError(
				f"{param_json_file} is incompatible with this run:\n  - "
				+ "\n  - ".join(problems)
				+ "\nUse a fresh --output_dir (or move the old one aside).")
		return param_json_file, False

	with open(param_json_file, "w", encoding="utf-8") as f:
		json.dump(payload, f, ensure_ascii=False, indent=2)

	return param_json_file, True


def build_step_history(prompt_history: List[Dict[str, Any]], sparql_history: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
	merged: List[Dict[str, Any]] = []

	for index, item in enumerate(sparql_history):
		if "search_type" in item and "sparql" in item:
			merged.append(
				{
					"trace_id": item.get("trace_id"),
					"fallback_index": index,
					"step": {
						"step_type": "sparql",
						"search_type": item.get("search_type", ""),
						"sparql": item.get("sparql", ""),
						"result_count": item.get("result_count", -1),
						"status": item.get("status", "ok"),
						"timed_out": item.get("timed_out", False),
						"filter_caused_empty": item.get("filter_caused_empty", False),
					},
				}
			)
			continue

		for operation, query in item.items():
			if operation in ("result_count", "trace_id"):
				continue
			merged.append(
				{
					"trace_id": item.get("trace_id"),
					"fallback_index": index,
					"step": {
						"step_type": "sparql",
						"search_type": operation,
						"sparql": query,
						"result_count": item.get("result_count", -1),
						"status": item.get("status", "ok"),
						"timed_out": item.get("timed_out", False),
						"filter_caused_empty": item.get("filter_caused_empty", False),
					},
				}
			)

	base_index = len(merged)
	for index, item in enumerate(prompt_history):
		step = {
			"step_type": "llm",
			"operation_type": item.get("type", ""),
			"prompt": item.get("prompt", ""),
			"input_tokens": item.get("input_tokens", -1),
			"output_tokens": item.get("output_tokens", -1),
			"candidate_size": item.get("candidate_size", item.get("candidates_size", -1)),
			"filtered_candidate_size": item.get("filtered_candidate_size", -1),
			"response": item.get("response", ""),
			"parsed_result": item.get("parsed_result", ""),
		}
		# pog-rank-cache audit only: absent for every other method, whose
		# step records therefore stay exactly as before.
		if "rank_cache" in item:
			step["trace_id"] = item.get("trace_id")
			step["rank_cache"] = item["rank_cache"]
		# pog-rank-score-stop audit only, likewise absent for every other method.
		if "rank_score_stop" in item:
			step["rank_score_stop"] = item["rank_score_stop"]
		merged.append(
			{
				"trace_id": item.get("trace_id"),
				"fallback_index": base_index + index,
				"step": step,
			}
		)

	has_trace = any(entry.get("trace_id") is not None for entry in merged)
	if has_trace:
		merged.sort(
			key=lambda entry: (
				entry.get("trace_id") if entry.get("trace_id") is not None else 10**9,
				entry.get("fallback_index", 10**9),
			)
		)

	return [entry["step"] for entry in merged]


def build_parser() -> argparse.ArgumentParser:
	parser = argparse.ArgumentParser(description="Run agent on dataset")
	parser.add_argument(
		"--method",
		type=str,
		default="tog",
		choices=["tog", "pog", "pog-rank-cache", "pog-rank-score-stop", "pog-depth-budget",
		         "pog-depth-fallback", "cor", "cor-rank-compact", "cot_prompt", "io_prompt"],
		help="reasoning method",
	)
	parser.add_argument("--dataset", type=str, default="webqsp", choices=["cwq", "webqsp", "qald10_en"])
	parser.add_argument("--kb", type=str, default="freebase", help="knowledge graph backend, e.g. freebase")
	parser.add_argument("--run_size", type=int, default=-1, help="number of questions to process (-1 for all)")
	parser.add_argument("--question_id", type=str, default="", help="run only the specified question id")
	parser.add_argument(
		"--question_ids_file",
		type=str,
		default="",
		help="run only the question ids listed in this file (one per line), in dataset order",
	)
	parser.add_argument("--relation_width", type=int, default=3, help="Final kept relations after relation_prune")
	parser.add_argument("--entity_width", type=int, default=3, help="Final kept entities after entity_prune")
	parser.add_argument(
		"--sample_relation_threshold",
		type=int,
		default=1000,
		help="Max relation candidate size entering relation_prune",
	)
	parser.add_argument(
		"--sample_entity_threshold",
		type=int,
		default=500,
		help="Max entity candidate size entering entity_prune",
	)
	parser.add_argument("--depth", type=int, default=3, help="Max search depth")
	parser.add_argument("--temperature_exploration", type=float, default=0.3)
	parser.add_argument("--temperature_reasoning", type=float, default=0.1)
	parser.add_argument("--max_token", type=int, default=512)
	parser.add_argument("--remove_unnecessary_rel", type=str2bool, default=True)
	parser.add_argument("--save_detail", type=str2bool, default=True)
	parser.add_argument(
		"--output_dir",
		type=str,
		default="",
		help=(
			"write predict.jsonl, param.json and detail JSONs here instead of "
			"results/<method>/<dataset>/<model>. Use it for smoke runs so they "
			"cannot append to or resume from a real experiment's predictions."
		),
	)
	parser.add_argument(
		"--log_level",
		type=str,
		default="INFO",
		choices=["DEBUG", "INFO", "WARNING", "ERROR"],
		help="python logging level",
	)
	return parser


def apply_method_depth(args: argparse.Namespace) -> Optional[Dict[str, Any]]:
	"""Fix the search depth for methods that define it themselves.

	pog-depth-budget IS a depth setting, so its depth comes from the dataset and
	replaces whatever --depth held; args.depth then carries the effective value
	into the agent and into param.json. Every other method keeps --depth and
	this returns None.
	"""
	if args.method != "pog-depth-budget":
		return None
	from chain_of_relations.methods.pog_depth_budget.agent import BASELINE_DEPTH_BY_DATASET, depth_for

	requested = args.depth
	args.depth = depth_for(args.dataset)
	return {
		"requested_depth": requested,
		"effective_depth": args.depth,
		"baseline_depth": BASELINE_DEPTH_BY_DATASET[args.dataset],
	}


def load_agent_class(method: str):
	if method == "tog":
		from chain_of_relations.methods.tog.agent import ToGAgent

		return ToGAgent

	if method == "pog":
		from chain_of_relations.methods.pog.agent import PoGAgent

		return PoGAgent

	if method == "pog-rank-cache":
		# C2 preliminary ablation: baseline PoG + exact per-question
		# relation_rank memoization (methods/pog_rank_cache/agent.py).
		from chain_of_relations.methods.pog_rank_cache.agent import PoGRankCacheAgent

		return PoGRankCacheAgent

	if method == "pog-rank-score-stop":
		# C2 mechanism validation: baseline PoG whose relation_rank generation
		# stops before the unused relevance_score field
		# (methods/pog_rank_score_stop/agent.py).
		from chain_of_relations.methods.pog_rank_score_stop.agent import PoGRankScoreStopAgent

		return PoGRankScoreStopAgent

	if method == "pog-depth-budget":
		# C2 mechanism validation: baseline PoG with a lower fixed search
		# depth per dataset (methods/pog_depth_budget/agent.py).
		from chain_of_relations.methods.pog_depth_budget.agent import PoGDepthBudgetAgent

		return PoGDepthBudgetAgent

	if method == "pog-depth-fallback":
		# Not a KGQA method: only PoG's depth-exhausted closed-book call, for
		# the depth-budget analysis (methods/pog_depth_fallback/agent.py).
		from chain_of_relations.methods.pog_depth_fallback.agent import PoGDepthFallbackAgent

		return PoGDepthFallbackAgent

	if method == "cor":
		from chain_of_relations.methods.cor.agent import CoRAgent

		return CoRAgent

	if method == "cor-rank-compact":
		# C2 preliminary intervention: baseline CoR with a <=10-word
		# relation_rank rationale (methods/cor_rank_compact/agent.py).
		from chain_of_relations.methods.cor_rank_compact.agent import CoRRankCompactAgent

		return CoRRankCompactAgent

	if method == "cot_prompt":
		from chain_of_relations.methods.cot_prompt.agent import CoTPromptAgent

		return CoTPromptAgent

	if method == "io_prompt":
		from chain_of_relations.methods.io_prompt.agent import IOPromptAgent

		return IOPromptAgent

	raise ValueError(f"Unsupported method: {method}")


def main() -> None:
	args = build_parser().parse_args()
	depth_budget = apply_method_depth(args)
	model_name = os.getenv("MODEL_NAME")
	openai_base_url = os.getenv("OPENAI_BASE_URL", "")
	if not model_name:
		raise ValueError("MODEL_NAME is required in environment")

	logging.basicConfig(
		level=getattr(logging, args.log_level.upper(), logging.INFO),
		format="%(asctime)s | %(levelname)s | %(message)s",
	)

	# Run-scoped measurement provenance, configured once here rather than
	# threaded through every event. Missing optional provenance is left empty
	# (serialized as null) and must never break the run.
	provenance = code_provenance()
	energy_events.configure(
		run_id=os.getenv("ENERGY_RUN_ID", "") or uuid.uuid4().hex,
		dataset=args.dataset,
		paradigm=args.method,
		model_name=model_name,
		model_revision=os.getenv("MODEL_REVISION", ""),
		git_commit=provenance["git_commit"] or "",
		hardware_id=os.getenv("ENERGY_HARDWARE_ID", "") or energy_events.detect_hardware_id(),
	)
	if energy_events.enabled():
		logging.info("energy events enabled | run_context=%s", energy_events.run_context())
	logging.info("code provenance | git_commit=%s git_dirty=%s run_mode=%s citable=%s",
	             provenance["git_commit"], provenance["git_dirty"],
	             os.getenv("ENERGY_RUN_MODE") or "unmeasured", os.getenv("ENERGY_RUN_CITABLE") or "n/a")

	if depth_budget:
		logging.info("pog-depth-budget | dataset=%s effective_depth=%s (baseline %s, --depth %s ignored)",
		             args.dataset, depth_budget["effective_depth"], depth_budget["baseline_depth"],
		             depth_budget["requested_depth"])

	datas, indicator, dataset_path = prepare_dataset(args.dataset)
	logging.info(f"Loaded dataset: {dataset_path}, size={len(datas)}")

	if args.question_id:
		target_qid = str(args.question_id)
		datas = [item for item in datas if str(item.get(indicator["question_id"])) == target_qid]
		if not datas:
			raise ValueError(f"question_id not found in dataset: {args.question_id}")
		logging.info(f"Filtered dataset by question_id={args.question_id}, size={len(datas)}")

	if args.question_ids_file:
		with open(Path(args.question_ids_file).expanduser(), encoding="utf-8") as f:
			wanted = {line.strip() for line in f if line.strip()}
		datas = [item for item in datas if str(item.get(indicator["question_id"])) in wanted]
		found = {str(item.get(indicator["question_id"])) for item in datas}
		if found != wanted:
			raise ValueError(f"question ids not found in dataset: {sorted(wanted - found)[:5]}")
		logging.info(f"Filtered dataset by question_ids_file={args.question_ids_file}, size={len(datas)}")

	AgentClass = load_agent_class(args.method)
	kg_backend = get_backend(args.kb)
	relation_width = int(args.relation_width)
	entity_width = int(args.entity_width)

	try:
		if args.method == "tog":
			agent = AgentClass(
				model_name=model_name,
				relation_width=relation_width,
				entity_width=entity_width,
				depth=args.depth,
				sample_relation_threshold=args.sample_relation_threshold,
				sample_entity_threshold=args.sample_entity_threshold,
				remove_unnecessary_rel=args.remove_unnecessary_rel,
				temperature_exploration=args.temperature_exploration,
				temperature_reasoning=args.temperature_reasoning,
				max_token=args.max_token,
				backend=kg_backend,
			)
		elif args.method in ("pog", "pog-rank-cache", "pog-rank-score-stop", "pog-depth-budget",
		                     "pog-depth-fallback"):
			agent = AgentClass(
				model_name=model_name,
				relation_width=relation_width,
				entity_width=entity_width,
				depth=args.depth,
				sample_relation_threshold=args.sample_relation_threshold,
				sample_entity_threshold=args.sample_entity_threshold,
				remove_unnecessary_rel=args.remove_unnecessary_rel,
				temperature_exploration=args.temperature_exploration,
				temperature_reasoning=args.temperature_reasoning,
				max_token=args.max_token,
				backend=kg_backend,
			)
		elif args.method in ("cor", "cor-rank-compact"):
			agent = AgentClass(
				model_name=model_name,
				relation_width=relation_width,
				depth=args.depth,
				sample_relation_threshold=args.sample_relation_threshold,
				remove_unnecessary_rel=args.remove_unnecessary_rel,
				temperature_exploration=args.temperature_exploration,
				temperature_reasoning=args.temperature_reasoning,
				max_token=args.max_token,
				backend=kg_backend,
			)
		elif args.method == "cot_prompt" or args.method == "io_prompt":
			agent = AgentClass(
				model_name=model_name,
				temperature_reasoning=args.temperature_reasoning,
				max_token=args.max_token,
				backend=kg_backend,
			)
		else:
			raise ValueError(f"Unsupported method: {args.method}")
	except Exception as e:
		logging.error("Failed to initialize %s agent: %s", args.method.upper(), e)
		raise SystemExit(1)

	model_dirname = model_name_to_dirname(model_name, openai_base_url)
	# --output_dir keeps a smoke or throwaway run out of the real results tree:
	# without it every run of the same method/dataset/model shares one
	# predict.jsonl, so a one-question run appends to a finished experiment.
	output_dir = (str(Path(args.output_dir).expanduser()) if args.output_dir
	              else str(PROJECT_ROOT / "results" / args.method / args.dataset / model_dirname))
	output_jsonl_file = str(Path(output_dir) / "predict.jsonl")
	param_payload = build_param_payload(args, dict(
		provenance,
		hardware_id=energy_events.run_context().get("hardware_id") or None,
		run_id=energy_events.run_context().get("run_id") or None,
		run_mode=os.getenv("ENERGY_RUN_MODE") or None,
		citable=_env_bool("ENERGY_RUN_CITABLE"),
		run_provenance_file=os.getenv("ENERGY_RUN_PROVENANCE_FILE") or None,
	))
	if depth_budget:
		param_payload["depth_budget"] = depth_budget
	try:
		param_json_file, param_created = save_or_check_param_json(output_dir, param_payload)
	except ParamConflictError as e:
		logging.error(str(e))
		raise SystemExit(2)
	if param_created:
		logging.info(f"created param file: {param_json_file}")
	else:
		logging.info(f"param file exists and matches this run (compatible resume): {param_json_file}")

	done_ids = set()
	if not args.question_id and os.path.exists(output_jsonl_file):
		with open(output_jsonl_file) as _f:
			done_ids = {json.loads(_l).get("id") for _l in _f if _l.strip()}
	logging.info(f"already done: {len(done_ids)} (id-based)")
	if model_dirname != str(model_name):
		logging.info(f"model_name path normalized: '{model_name}' -> '{model_dirname}'")

	counter = 0
	for data in tqdm(datas):
		counter += 1
		if data.get(indicator["question_id"]) in done_ids:
			continue
		if args.run_size > 0 and counter > args.run_size:
			break

		valid, err = validate_data_item(data, indicator)
		if not valid:
			logging.error(f"Data validation failed for item {counter}: {err}")
			continue

		question_id = data[indicator["question_id"]]
		energy_events.set_question(question_id)
		question = data[indicator["question"]]
		gold_answer = data.get(indicator["gold_answer"], [])
		sparql = data.get("sparql") or data.get("SPARQL") or ""
		raw_topic_entity = data.get(indicator["topic_entity"], [])
		logging.info(
			"[RUN][%s] Start qid=%s | question=%s | topic_entities=%s",
			args.method.upper(),
			question_id,
			question,
			len(raw_topic_entity) if isinstance(raw_topic_entity, list) else 0,
		)

		topic_entities = normalize_topic_entities(raw_topic_entity)
		if not topic_entities:
			logging.error(f"No valid topic entities for question {question_id}")
			continue

		prompt_history: List[Dict[str, Any]] = []
		sparql_history: List[Dict[str, Any]] = []
		result = agent.answer(
			question=question,
			topic_entities=topic_entities,
			prompt_history=prompt_history,
			sparql_history=sparql_history,
		)

		jsonl_item = {
			"action": result.get("action", ""),
			"id": question_id,
			"question": question,
			"gold_answer": gold_answer if isinstance(gold_answer, list) else [],
			"results": normalize_results(result.get("results", [])),
			"reasoning_chains": result.get("reasoning_chains", ""),
		}
		if "rank_cache" in result:  # pog-rank-cache per-question audit counters
			jsonl_item["rank_cache"] = result["rank_cache"]
		append_jsonl(output_jsonl_file, jsonl_item)

		if args.save_detail:
			detail_output = str(Path(output_dir) / f"{question_id}.json")
			step_history = result.get("step_history")
			if not isinstance(step_history, list) or len(step_history) == 0:
				step_history = build_step_history(
					prompt_history=result.get("prompt_history", prompt_history),
					sparql_history=result.get("sparql_history", sparql_history),
				)
			detail = {
				"id": question_id,
				"question": question,
				"sparql": sparql,
				"topic_entities": raw_topic_entity if isinstance(raw_topic_entity, list) else [],
				"gold_answer": gold_answer if isinstance(gold_answer, list) else [],
				"results": jsonl_item["results"],
				"reasoning_chains": result.get("reasoning_chains", ""),
				"step_history": step_history,
			}
			if "rank_cache" in result:
				detail["rank_cache"] = result["rank_cache"]
			save_detail_json(detail_output, detail)

		logging.info(
			f"[{args.method.upper()}][{args.dataset}] Done {question_id} | action={jsonl_item['action']} "
			f"| pred={len(jsonl_item['results'])} | llm_steps={len(prompt_history)} | sparql_steps={len(sparql_history)}"
		)

	print("=== run_agent done ===")
	print("output_jsonl:", output_jsonl_file)
	rank_totals = getattr(agent, "rank_cache_run_totals", None)
	if rank_totals:  # pog-rank-cache only: run-level totals for this process
		lookups = rank_totals["lookups"]
		print("rank_cache totals (this process):", dict(
			rank_totals, hit_rate=(rank_totals["hits"] / lookups) if lookups else None))


if __name__ == "__main__":
	main()

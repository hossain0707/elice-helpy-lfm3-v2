# Established Variant A; fresh V2 selected checkpoint and records only.
import hashlib

import html

import json

import re

import time

MAX_MODEL_CALLS = 6

MAX_ACTION_STEPS = MAX_MODEL_CALLS - 1

class GenerationFailure(ValueError):
    def __init__(self, record):
        super().__init__("Incomplete or malformed JSON generation")
        self.record = record

TOOL_CONTRACT = {
    "calculator": {"expression": "string: numeric constants, parentheses and + - * / only; <=200 characters"},
    "convert_units": {"value": "finite bounded number", "from_unit": "one of g kg cm m", "to_unit": "one of g kg cm m", "dimensions": "g/kg mass; cm/m length; same dimension only"},
    "search_knowledge_base": {"query": "nonempty string; searches the supplied teaching notes"},
    "final": {}, "clarify": {"question": "nonempty focused request for missing input"}, "abstain": {}}

ACTION_SYSTEM = "You are Helpy. Choose one next action using given facts and actual observations. Return JSON with thought (brief action rationale), name, and arguments. Never invent inputs. Reuse result units. Finish when sufficient evidence exists. Contract: " + json.dumps(TOOL_CONTRACT, separators=(",", ":"))

FINAL_SYSTEM = "You are Helpy. Return JSON with reasoning and response strings. Explain briefly using relevant actual evidence. Preserve units and factors. Ask for missing input or state an appropriate limitation."

def obj(properties):
    return {"type": "object", "properties": properties, "required": list(properties), "additionalProperties": False}

def action_schema(name, properties):
    return obj({"thought": {"type": "string"}, "name": {"const": name}, "arguments": obj(properties)})

ACTION_SCHEMA = {"anyOf": [
    action_schema("calculator", {"expression": {"type": "string"}}),
    action_schema("convert_units", {"value": {"type": "number"}, "from_unit": {"enum": ["g", "kg", "cm", "m"]}, "to_unit": {"enum": ["g", "kg", "cm", "m"]}}),
    action_schema("search_knowledge_base", {"query": {"type": "string"}}),
    action_schema("final", {}), action_schema("clarify", {"question": {"type": "string"}}), action_schema("abstain", {})]}

ANSWER_SCHEMA = obj({"reasoning": {"type": "string"}, "response": {"type": "string"}})

def serialize_context(query, history):
    return query + "\n" + "\n".join(history)

def action_entry(call):
    return "Previous action: " + json.dumps(call, ensure_ascii=False, separators=(",", ":"))

def observation_entry(observation):
    return "Actual observation: " + json.dumps(observation, separators=(",", ":"))

def format_helpy(answer):
    # This is application serialization, never reported as raw learned compliance.
    return "<reasoning>" + html.escape(answer["reasoning"], quote=False) + "</reasoning>\n<response>" + html.escape(answer["response"], quote=False) + "</response>"

def format_ok(text):
    return bool(re.fullmatch(r"<reasoning>[^<>]+</reasoning>\s*<response>[^<>]+</response>", text, re.S))

class HelpyAgent:
    def __init__(self, generate, execute, validate):
        self.generate, self.execute, self.validate = generate, execute, validate

    def run(self, query, print_trace=True):
        if not isinstance(query, str) or not query.strip() or len(query) > 4000:
            raise ValueError("Query must contain 1-4000 characters")
        started = time.perf_counter(); trace = []; history = []; seen = set(); generations = []
        termination = None; terminal_action = None; answer = None; failure = None; model_calls = 0
        def emit(event):
            trace.append(event)
            if print_trace: print("REACT_TRACE", json.dumps(event, ensure_ascii=False))
        try:
            for step in range(1, MAX_ACTION_STEPS + 1):
                model_calls += 1
                call, generation = self.generate("action", ACTION_SYSTEM, serialize_context(query, history))
                generations.append(generation); self.validate(call, ACTION_SCHEMA)
                if not call["thought"].strip(): raise ValueError("Empty action rationale")
                history.append(action_entry(call))
                event = {"step": step, "thought": call["thought"], "action": call, "decision_source": "fine_tuned_model"}
                terminal_action = call["name"]
                if terminal_action in ("final", "clarify", "abstain"):
                    if terminal_action == "clarify" and not call["arguments"]["question"].strip():
                        raise ValueError("Empty clarification question")
                    termination = terminal_action; emit(event); break
                key = json.dumps({"name": call["name"], "arguments": call["arguments"]}, sort_keys=True)
                if key in seen:
                    observation = {"ok": False, "error": "Repeated identical action blocked by application; no new tool execution"}
                    event["executed"] = False; termination = "repeat_guard"
                else:
                    seen.add(key); observation = self.execute(call["name"], call["arguments"]); event["executed"] = True
                event["observation"] = observation; history.append(observation_entry(observation)); emit(event)
                if termination: break
            if termination is None: termination = "step_budget"
            if termination in ("step_budget", "repeat_guard"):
                history.append("Application control: tool loop stopped (" + termination + "). Report only established evidence and explicitly acknowledge any unresolved request.")
            model_calls += 1
            result, generation = self.generate("answer", FINAL_SYSTEM, serialize_context(query, history))
            generations.append(generation); self.validate(result, ANSWER_SCHEMA)
            if not all(result[k].strip() for k in ("reasoning", "response")): raise ValueError("Empty answer field")
            answer = format_helpy(result)
            emit({"event": "ANSWER", "source": "fine_tuned_model", "answer_fields": result, "termination": termination})
        except Exception as exc:
            if hasattr(exc, "record"): generations.append(exc.record)
            failure = type(exc).__name__ + ": " + str(exc)[:500]
            emit({"event": "EXECUTION_FAILURE", "error": failure, "source": "application"})
            # Visible operational failure, not a fabricated model answer or success.
            answer = format_helpy({"reasoning": "The agent encountered an execution failure; no verified answer was produced.", "response": "I could not complete this request reliably. Please retry or consult the recorded error."})
            termination = "execution_failure"
        if print_trace: print("HELPY_ANSWER", answer)
        return {"query": query, "answer": answer, "trace": trace, "generations": generations,
                "termination": termination, "terminal_action": terminal_action, "failure": failure,
                "format_ok": format_ok(answer), "format_source": "application serialization of model JSON; failure fallback explicitly labelled",
                "latency_s": time.perf_counter() - started, "action_steps": sum("step" in e for e in trace),
                "tool_executions": sum(e.get("executed", False) for e in trace),
                "model_calls": model_calls, "max_model_calls": MAX_MODEL_CALLS}

def make_model_generator(model, tokenizer):
    import torch
    import xgrammar as xgr
    from xgrammar.contrib.hf import LogitsProcessor
    compiler = xgr.GrammarCompiler(xgr.TokenizerInfo.from_huggingface(tokenizer, vocab_size=model.config.vocab_size))
    grammars = {"action": compiler.compile_json_schema(json.dumps(ACTION_SCHEMA)), "answer": compiler.compile_json_schema(json.dumps(ANSWER_SCHEMA))}
    model.eval(); model.config.use_cache = True
    def generate(kind, system, user):
        prompt = tokenizer.apply_chat_template([{"role": "system", "content": system}, {"role": "user", "content": user}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        batch = tokenizer(prompt, add_special_tokens=False, return_tensors="pt").to(model.get_input_embeddings().weight.device)
        length = batch["input_ids"].shape[1]
        # Generous but bounded context; never silently truncate observations.
        if length + 512 > min(8192, getattr(model.config, "max_position_embeddings", 8192)): raise ValueError("Context budget exceeded")
        if batch["input_ids"].is_cuda: torch.cuda.synchronize()
        start = time.perf_counter()
        with torch.inference_mode():
            output = model.generate(**batch, max_new_tokens=512, do_sample=False, pad_token_id=tokenizer.pad_token_id, logits_processor=[LogitsProcessor(grammars[kind])])
        if batch["input_ids"].is_cuda: torch.cuda.synchronize()
        raw = tokenizer.decode(output[0, length:], skip_special_tokens=True)
        record = {"kind": kind, "raw": raw, "raw_sha256": hashlib.sha256(raw.encode()).hexdigest(), "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(), "input_tokens": length, "generated_tokens": int(output.shape[1] - length), "latency_s": time.perf_counter() - start, "termination_reason": "eos" if int(output[0, -1]) in ([tokenizer.eos_token_id] if isinstance(tokenizer.eos_token_id, int) else tokenizer.eos_token_id or []) else "generation_limit_or_other_stop"}
        try: parsed = json.loads(raw)
        except json.JSONDecodeError as exc:
            # Retain malformed raw generation in an exception attached by caller.
            raise GenerationFailure(record) from exc
        return parsed, record
    return generate



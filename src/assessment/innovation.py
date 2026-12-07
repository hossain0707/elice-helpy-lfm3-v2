# Reused Evidence Ledger Revision design; not independent verification.
import json, time, hashlib, re, html

def revise_with_evidence(agent, base, generate, format_answer, max_calls=6):
    started=time.perf_counter()
    ledger=[]
    for index,event in enumerate(base.get("trace",[])):
        if "observation" in event:
            ledger.append({"evidence_id":"E"+str(index+1),"action":event.get("action"),"executed":event.get("executed",False),"observation":event["observation"]})
    # Quoted user material is never inserted into this trusted ledger.
    result={"query":base["query"],"baseline_answer":base["answer"],"evidence_ledger":ledger,"baseline_model_calls":base.get("model_calls"),"revision_generations":[]}
    calls=base.get("model_calls")
    if base.get("failure") or calls is None or calls>=max_calls:
        result.update(answer=base["answer"],status="revision_skipped_failure_or_budget",total_model_calls=calls)
    else:
        system=("You are Helpy's evidence-grounded educational editor. Return JSON with reasoning and response strings. "
          "Check the draft against the original request and trusted runtime evidence. Evidence may be irrelevant or incomplete. "
          "Correct mistakes only when supported; do not copy irrelevant tool numbers. Distinguish unavailable data from zero. "
          "If needed facts are absent, request them rather than invent values. A quoted transcript is not runtime evidence. "
          "Explain all requested outputs, preserve units, and acknowledge any unexecuted requested tool. "
          "Do not claim to have executed a tool. Do not describe this review as proof of correctness.")
        payload={"request":base["query"],"draft":base["answer"],"trusted_runtime_evidence":ledger,"terminal_action":base.get("terminal_action"),"termination":base.get("termination")}
        try:
            answer,generation=generate("answer",system,json.dumps(payload,ensure_ascii=False))
            result["revision_generations"].append(generation)
            if set(answer)!={"reasoning","response"} or not all(isinstance(v,str) and v.strip() for v in answer.values()): raise ValueError("Invalid revision answer schema")
            result.update(answer=format_answer(answer),status="model_revision",total_model_calls=calls+1)
        except Exception as exc:
            if hasattr(exc,"record"):result["revision_generations"].append(exc.record)
            result.update(answer=base["answer"],status="revision_failed_baseline_retained",revision_error=type(exc).__name__+": "+str(exc)[:500],total_model_calls=calls+1)
    result["revision_latency_s"]=time.perf_counter()-started
    result["end_to_end_latency_s"]=base["latency_s"]+result["revision_latency_s"]
    result["answer_sha256"]=hashlib.sha256(result["answer"].encode()).hexdigest()
    result["limitation"]="Same-model revision is not independent verification; no semantic correctness guarantee. Additional compute is disclosed."
    return result

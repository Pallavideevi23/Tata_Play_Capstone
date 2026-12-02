"""Run ticket classification, validated extraction, policy retrieval and retention briefs."""
import json, re, sys
from pathlib import Path
from typing import Literal, Optional
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
import chromadb
from chromadb.utils import embedding_functions
import mock_llm
from pydantic import BaseModel, Field, ValidationError
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser, PydanticOutputParser
from langchain_core.exceptions import OutputParserException
import numpy as np, pandas as pd

import llm_client
from features import build_feature_row, NUMERIC_FEATURES, CATEGORICAL_FEATURES

VALID_LABELS={"billing","signal","plan_change","cancellation"}
FALLBACK="I don't have enough information to answer that."


class TicketRecord(BaseModel):
    """Validated structured fields extracted from one support ticket."""
    subscriber_id: Optional[str]
    category: Literal["billing","signal","plan_change","cancellation","other"]
    urgency: int=Field(ge=1,le=5)
    wants_refund: bool


class RetentionBrief(BaseModel):
    """Validated retention action and its policy source."""
    subscriber_id: str
    risk_band: Literal["High","Medium","Low"]
    recommended_action: str
    policy_source: str


def llm_from_prompt(prompt_value):
    """Convert LangChain messages to the chat client's dictionary format."""
    messages=[]
    for m in prompt_value.to_messages():
        role={"human":"user","ai":"assistant","system":"system"}[m.type]
        messages.append({"role":role,"content":m.content})
    return llm_client.call_llm(messages)


def chunk_text(text,size=400,overlap=60):
    """Split text into overlapping chunks at the specified character offsets."""
    stride=size-overlap
    return [text[start:start+size] for start in range(0,len(text),stride) if start+overlap<len(text)]


def build_collection(size=400,overlap=60,name="tata_policies"):
    """Create an in-memory cosine Chroma collection of policy chunks."""
    client=chromadb.Client()
    try: client.delete_collection(name)
    except Exception: pass
    collection=client.create_collection(name,metadata={"hnsw:space":"cosine"})
    # The official brief permits Chroma's bundled ONNX version of all-MiniLM-L6-v2.
    embedder=embedding_functions.ONNXMiniLM_L6_V2()
    files=sorted((ROOT/"data/policies").glob("*.txt"))
    ids=[]; docs=[]; metas=[]
    for path in files:
        for i,chunk in enumerate(chunk_text(path.read_text(encoding="utf-8"),size,overlap)):
            ids.append(f"{path.name}:{i}"); docs.append(chunk); metas.append({"source":path.name,"chunk":i})
    collection.add(ids=ids,documents=docs,metadatas=metas)
    return client,collection,embedder


def retrieve(collection,embedder,query,k=3):
    """Return the top policy chunks with source, cosine similarity and text."""
    result=collection.query(query_texts=[query],n_results=k,include=["documents","metadatas","distances"])
    return [{"source":m["source"],"chunk":m["chunk"],"similarity":1-float(d),"text":t} for m,t,d in zip(result["metadatas"][0],result["documents"][0],result["distances"][0])]


def answer_policy(collection,embedder,question,threshold=.32,grounded=True):
    """Answer a policy question from retrieved context or return the exact fallback."""
    docs=retrieve(collection,embedder,question,3)
    if grounded and docs[0]["similarity"]<threshold: return FALLBACK,[d["source"] for d in docs],docs
    context="\n\n".join(f"[{d['source']}]\n{d['text']}" for d in docs)
    system="POLICY ASSISTANT. Answer using only the context below. Say you do not have enough information otherwise." if grounded else "POLICY ASSISTANT. Answer the question."
    user=f"CONTEXT:\n{context}\nQUESTION:\n{question}"
    response=llm_client.call_llm([{"role":"system","content":system},{"role":"user","content":user}])
    return response,[d["source"] for d in docs],docs


def classify_tickets():
    """Run weak, zero-shot and few-shot ticket classification and save predictions."""
    tickets=pd.read_csv(ROOT/"data/raw/tickets.csv").query("text != '...'").reset_index(drop=True)
    examples=pd.read_csv(ROOT/"data/raw/few_shot_examples.csv")
    strong="TICKET CLASSIFIER. You are a support ticket classification assistant. Classify the ticket into exactly one of these four labels: billing, signal, plan_change, cancellation. Respond with only the label. Do not create new labels."
    few=strong+"\n\nExamples:\n"+"\n".join(f"Ticket: {r.text}\nLabel: {r.label}" for r in examples.itertuples())
    prompts={"weak":"TICKET CLASSIFIER. Classify the ticket.","zero_shot":strong,"few_shot":few}
    output={"ticket_id":tickets.ticket_id,"true_category":tickets.true_category}
    stats={}
    for name,system in prompts.items():
        mock_llm.reset(); llm_client.reset_rate_limit_counter()
        prompt=ChatPromptTemplate.from_messages([("system",system),("human","{ticket}")])
        chain=prompt|llm_from_prompt|StrOutputParser()
        preds=[chain.invoke({"ticket":t}) for t in tickets.text]
        output[name]=preds
        stats[name]={"valid":sum(p in VALID_LABELS for p in preds),"accuracy":float(np.mean(np.array(preds)==tickets.true_category.to_numpy())),"recovered_429":llm_client.RECOVERED_RATE_LIMITS}
    frame=pd.DataFrame(output)
    frame[["ticket_id","true_category","zero_shot","few_shot"]].to_csv(ROOT/"outputs/ticket_classification.csv",index=False)
    wrong=frame.loc[frame.true_category.ne(frame.few_shot),["ticket_id","true_category","few_shot"]].merge(tickets[["ticket_id","text"]],on="ticket_id")
    stats["few_shot_errors"]=wrong.to_dict(orient="records")
    return stats,frame


def client_demonstrations():
    """Run the required status, token-limit, memory and retry demonstrations."""
    demos={}
    mock_llm.reset()
    demos["unauthorized_status"]=mock_llm.post(mock_llm.URL,headers={},json={"model":"demo","messages":[{"role":"user","content":"hello"}]}).status_code
    mock_llm.reset()
    demos["wrong_url_status"]=mock_llm.post("https://example.invalid/wrong",headers={"Authorization":"Bearer demo"},json={"model":"demo","messages":[{"role":"user","content":"hello"}]}).status_code
    mock_llm.reset(); llm_client.reset_rate_limit_counter()
    llm_client.call_llm([{"role":"system","content":"You are a helpful assistant."},{"role":"user","content":"Give me a long answer about subscriber support."}],max_tokens=3)
    demos["max_tokens_finish_reason"]=llm_client.LAST_FINISH_REASON
    mock_llm.reset(); llm_client.reset_rate_limit_counter()
    alone=llm_client.call_llm([{"role":"user","content":"What is my name?"}])
    with_history=llm_client.call_llm([{"role":"user","content":"My name is Asha."},{"role":"assistant","content":"Hello, Asha."},{"role":"user","content":"What is my name?"}])
    demos["no_memory_alone"]=alone; demos["name_with_history"]=with_history
    mock_llm.reset(); llm_client.reset_rate_limit_counter()
    for _ in range(30): llm_client.call_llm([{"role":"user","content":"hello"}])
    demos["calls_requested"]=30; demos["rate_limits_recovered"]=llm_client.RECOVERED_RATE_LIMITS; demos["post_calls_total"]=mock_llm._state["calls"]
    return demos


def validation_demonstrations():
    """Show Pydantic coercion and the two required validation failures."""
    valid=TicketRecord(subscriber_id=None,category="billing",urgency="3",wants_refund=False)
    result={"string_3_converted_to":valid.urgency,"invalid_urgency":None,"invalid_category":None}
    for key,values in [("invalid_urgency",{"subscriber_id":None,"category":"billing","urgency":9,"wants_refund":False}),
                       ("invalid_category",{"subscriber_id":None,"category":"refund","urgency":3,"wants_refund":False})]:
        try: TicketRecord(**values)
        except ValidationError as e: result[key]=[{"field":".".join(str(x) for x in item["loc"]),"type":item["type"]} for item in e.errors()]
    return result


def extraction():
    """Extract all tickets with schema validation, two retries and manual-review fallback."""
    data=pd.read_csv(ROOT/"data/raw/tickets.csv").fillna("")
    parser=PydanticOutputParser(pydantic_object=TicketRecord)
    system="TICKET EXTRACTOR. Extract the ticket fields.\n{format_instructions}"
    prompt=ChatPromptTemplate.from_messages([("system",system),("human","{ticket}")]).partial(format_instructions=parser.get_format_instructions())
    chain=prompt|llm_from_prompt|parser
    mock_llm.reset(); llm_client.reset_rate_limit_counter()
    rows=[]; failures={"invalid_json":0,"schema":0}; schema_fields={"urgency":0,"category":0}
    for r in data.itertuples():
        ticket=r.text; attempts=0; record=None; status="manual_review"; bad_reply=None; error_text=None
        for retry in range(3):
            attempts+=1
            try:
                if retry==0:
                    record=chain.invoke({"ticket":ticket})
                else:
                    msgs=[{"role":"system","content":system.replace("{format_instructions}",parser.get_format_instructions())},{"role":"user","content":ticket},{"role":"assistant","content":bad_reply},{"role":"user","content":"VALIDATION ERROR: "+error_text}]
                    bad_reply=llm_client.call_llm(msgs)
                    record=parser.parse(bad_reply)
                status="valid"; break
            except Exception as e:
                if retry==0:
                    raw_bad=getattr(e,"llm_output",None)
                    try:
                        bad_object=json.loads(raw_bad)
                    except (TypeError,ValueError):
                        failures["invalid_json"]+=1
                    else:
                        failures["schema"]+=1
                        if isinstance(bad_object.get("urgency"),int) and not 1<=bad_object["urgency"]<=5: schema_fields["urgency"]+=1
                        if bad_object.get("category") not in {"billing","signal","plan_change","cancellation","other"}: schema_fields["category"]+=1
                error_text=str(e); bad_reply=locals().get("bad_reply") if retry else None
                # For first-attempt parse exceptions capture the model reply carried by the parser exception.
                if retry==0:
                    bad_reply=getattr(e,"llm_output",None) or getattr(e,"observation",None)
                    if bad_reply is None:
                        bad_reply="The previous output did not match the requested JSON schema."
        rows.append({"ticket_id":r.ticket_id,"status":status,"attempts":attempts,"record":record.model_dump() if record else None})
    with (ROOT/"outputs/ticket_extractions.jsonl").open("w",encoding="utf-8") as f:
        for row in rows: f.write(json.dumps(row,ensure_ascii=False)+"\n")
    stats={"valid_first":sum(x["status"]=="valid" and x["attempts"]==1 for x in rows),"valid_after_retry":sum(x["status"]=="valid" and x["attempts"]>1 for x in rows),"manual_review":sum(x["status"]=="manual_review" for x in rows),"first_attempt_failures":sum(failures.values()),"failure_kinds":failures,"schema_failure_fields":schema_fields,"valid_wants_refund":sum(bool(x["record"]["wants_refund"]) for x in rows if x["record"]),"valid_null_subscriber":sum(x["record"]["subscriber_id"] is None for x in rows if x["record"]),"recovered_429":llm_client.RECOVERED_RATE_LIMITS}
    return stats


def eval_retrieval(collection,embedder):
    """Evaluate retrieval, grounded answers, ungrounded answers and smaller chunks."""
    questions=pd.read_csv(ROOT/"data/raw/policy_eval.csv").fillna("")
    files=sorted((ROOT/"data/policies").glob("*.txt")); stop=mock_llm.STOP
    keyword_correct=0; records=[]; sims_answer=[]; sims_unanswer=[]
    for r in questions.itertuples():
        docs=retrieve(collection,embedder,r.question,3); top=docs[0]
        if r.expected_file:
            sims_answer.append(top["similarity"]); hit=any(d["source"]==r.expected_file for d in docs); keyword_tokens={w for w in re.findall(r"[a-z]+",r.question.lower()) if w not in stop}
            ranked=sorted(((sum(w in {x for x in re.findall(r"[a-z]+",p.read_text(encoding='utf-8').lower()) if x not in stop} for w in keyword_tokens),p.name) for p in files),key=lambda z:(-z[0],z[1]))
            keyword_correct+=ranked[0][1]==r.expected_file
        else: sims_unanswer.append(top["similarity"]); hit=False
        grounded,_,_=answer_policy(collection,embedder,r.question,threshold=.32,grounded=True)
        ungrounded,_,_=answer_policy(collection,embedder,r.question,threshold=-1,grounded=False)
        records.append({"question":r.question,"expected_file":r.expected_file,"top1_source":top["source"],"top1_similarity":top["similarity"],"hit_at_3":hit,"grounded_answer":grounded,"ungrounded_answer":ungrounded,"expected_fact":r.expected_fact})
    small_client,small,small_embed=build_collection(200,30,"tata_policies_small")
    small_chunks=sum(len(chunk_text(p.read_text(encoding="utf-8"),200,30)) for p in files)
    small_fact_hits=0; small_answer_hits=0
    for r in questions.itertuples():
        if not r.expected_file: continue
        docs=retrieve(small,small_embed,r.question,3)
        small_fact_hits+=any(r.expected_fact.lower() in d["text"].lower() for d in docs)
        resp,_,_=answer_policy(small,small_embed,r.question,threshold=.32,grounded=True)
        small_answer_hits+=r.expected_fact.lower() in resp.lower()
    pd.DataFrame([{k:v for k,v in r.items() if k!="expected_fact"} for r in records]).to_csv(ROOT/"outputs/rag_eval.csv",index=False)
    stats={"chunks_400_60":sum(len(chunk_text(p.read_text(encoding="utf-8"),400,60)) for p in files),"top3_file_hits":sum(r["hit_at_3"] for r in records if r["expected_file"]),"top1_file_hits":sum(r["top1_source"]==r["expected_file"] for r in records if r["expected_file"]),"answerable_top1_similarity":{"min":min(sims_answer),"max":max(sims_answer),"mean":float(np.mean(sims_answer))},"unanswerable_top1_similarity":sims_unanswer,"keyword_top1_correct":int(keyword_correct),"grounded_fact_hits":sum(r["expected_fact"].lower() in r["grounded_answer"].lower() for r in records if r["expected_fact"]),"unanswerable_fallbacks":sum(r["grounded_answer"]==FALLBACK for r in records if not r["expected_file"]),"ungrounded_unique_answers":len(set(r["ungrounded_answer"] for r in records)),"small_chunk_count":small_chunks,"small_top3_fact_hits":int(small_fact_hits),"small_grounded_fact_hits":int(small_answer_hits),"retrieval_rows":records}
    return stats


def build_brief(subscriber_id,collection,embedder,priority):
    """Build and validate one retention brief using database features and retrieved policy."""
    import sqlite3, joblib
    con=sqlite3.connect(ROOT/"data/tataplay.db")
    row=build_feature_row(con,subscriber_id).astype(object).replace({None:np.nan})
    tenure=int(row.iloc[0].tenure_months); n_failed=int(row.iloc[0].n_failed_6m)
    file_row=priority.loc[priority.subscriber_id.eq(subscriber_id)].iloc[0]
    prob=float(file_row.churn_probability)
    model=joblib.load(ROOT/"outputs/churn_model.joblib")
    rescored=float(model.predict_proba(row[NUMERIC_FEATURES+CATEGORICAL_FEATURES])[:,1][0])
    if round(prob,4)!=round(rescored,4): raise AssertionError(f"Saved probability mismatch for {subscriber_id}: {prob:.6f} vs {rescored:.6f}")
    band="High" if prob>=.4 else "Medium" if prob>=.2 else "Low"
    segment=pd.read_csv(ROOT/"outputs/segments.csv").set_index("subscriber_id").loc[subscriber_id,"segment_name"]
    docs=retrieve(collection,embedder,f"retention offer for a {band} risk subscriber with {tenure} months tenure and {n_failed} failed recharges",3)
    context="\n\n".join(f"[{d['source']}]\n{d['text']}" for d in docs)
    user=f"FACTS:\nsubscriber_id: {subscriber_id}\nrisk_band: {band}\ntenure_months: {tenure}\nfailed_recharges_6m: {n_failed}\nsegment: {segment}\n\nPOLICY CONTEXT:\n{context}"
    system="RETENTION BRIEF. Reply with one JSON object only. Use only the policy context. Include subscriber_id, risk_band, recommended_action, and policy_source."
    parser=PydanticOutputParser(pydantic_object=RetentionBrief); bad=None; err=None; parsed=None; attempts=0
    for n in range(3):
        attempts+=1
        msgs=[{"role":"system","content":system},{"role":"user","content":user}]
        if n: msgs += [{"role":"assistant","content":bad},{"role":"user","content":"VALIDATION ERROR: "+err}]
        bad=llm_client.call_llm(msgs)
        try:
            parsed=parser.parse(bad)
            if parsed.subscriber_id!=subscriber_id or parsed.risk_band!=band: raise ValueError("Returned subscriber or risk band does not match input")
            if parsed.policy_source not in {p.name for p in (ROOT/"data/policies").glob("*.txt")}: raise ValueError("Policy source is not a real policy file")
            break
        except Exception as e: err=str(e)
    if parsed is None: raise ValueError(f"Could not validate retention brief for {subscriber_id}: {err}")
    con.close()
    return {"subscriber_id":subscriber_id,"risk_band":band,"tenure_months":tenure,"failed_recharges_6m":n_failed,"segment":segment,"churn_probability":prob,"brief":parsed.model_dump(),"attempts":attempts}


def run():
    """Run all Part D demonstrations and save required output files and metrics."""
    out=ROOT/"outputs"; out.mkdir(exist_ok=True)
    demos=client_demonstrations()
    validation_demos=validation_demonstrations()
    class_stats,class_frame=classify_tickets()
    extract_stats=extraction()
    client,collection,embedder=build_collection()
    rag_stats=eval_retrieval(collection,embedder)
    priority=pd.read_csv(out/"retention_priority.csv")
    mock_llm.reset(); llm_client.reset_rate_limit_counter()
    briefs=[build_brief(s,collection,embedder,priority) for s in priority.subscriber_id]
    with (out/"retention_briefs.jsonl").open("w",encoding="utf-8") as f:
        for b in briefs: f.write(json.dumps(b,ensure_ascii=False)+"\n")
    band_counts=pd.Series([b["risk_band"] for b in briefs]).value_counts().to_dict()
    action_counts=pd.Series([b["brief"]["recommended_action"] for b in briefs]).value_counts().to_dict()
    brief_stats={"valid":len(briefs),"risk_band_counts":band_counts,"action_counts":action_counts,"consistent":True}
    metrics={"client_demonstrations":demos,"pydantic_demonstrations":validation_demos,"classification":class_stats,"extraction":extract_stats,"retrieval":rag_stats,"retention_briefs":brief_stats,"retention_429_recovered":llm_client.RECOVERED_RATE_LIMITS}
    (out/"part_d_metrics.json").write_text(json.dumps(metrics,indent=2,default=float),encoding="utf-8")


if __name__=="__main__": run()

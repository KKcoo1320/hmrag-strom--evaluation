# HM-RAG And STORM To WTB Node Mapping

This note captures the practical mapping from the upstream agentic RAG projects we inspected into WTB-native workflow nodes.

The goal is not full upstream reproduction. The goal is to preserve each project's agent organization pattern and translate it into explicit WTB steps with checkpointable state.

## HM-RAG

### Upstream pattern

HM-RAG follows a hierarchical multi-agent structure:

1. Decomposition Agent
2. Multi-source Retrieval Agents
3. Decision / Summary Agent

Repository inspected:
- `/Users/wangbozhi/Documents/New project/hmrag_official_attempt/HMRAG`

Relevant upstream files:
- `/Users/wangbozhi/Documents/New project/hmrag_official_attempt/HMRAG/agents/decompose_agent.py`
- `/Users/wangbozhi/Documents/New project/hmrag_official_attempt/HMRAG/agents/multi_retrieval_agents.py`
- `/Users/wangbozhi/Documents/New project/hmrag_official_attempt/HMRAG/agents/summary_agent.py`
- `/Users/wangbozhi/Documents/New project/hmrag_official_attempt/HMRAG/retrieval/vector_retrieval.py`
- `/Users/wangbozhi/Documents/New project/hmrag_official_attempt/HMRAG/retrieval/graph_retrieval.py`
- `/Users/wangbozhi/Documents/New project/hmrag_official_attempt/HMRAG/retrieval/web_retrieval.py`

### Recommended WTB mapping

`decompose_query`
- Responsibility: rewrite the user question into one or more intent-aware sub-queries.
- Input state:
  - `question`
  - `metamap_phrases` if available
- Output state:
  - `query_tokens`
  - `sub_queries`

`retrieve_candidates`
- Responsibility: run retrieval over multiple evidence channels.
- Upstream equivalent:
  - vector retrieval
  - graph retrieval
  - web retrieval
- Input state:
  - `sub_queries`
  - retrieval config such as `top_k`
- Output state:
  - `retrieved_chunks`
  - `retrieval_trace`
  - `top_contexts`

`route_and_select`
- Responsibility: aggregate evidence, compare answer candidates, and choose a final answer.
- Input state:
  - `retrieved_chunks`
  - `options`
  - `question_tokens`
- Output state:
  - `selected_contexts`
  - `predicted_idx`
  - `predicted_answer`
  - `confidence_margin`

`evaluate_prediction`
- Responsibility: score the final output against the label.
- Input state:
  - `predicted_idx`
  - `answer_idx`
- Output state:
  - `correct`
  - `accuracy`
  - `overall_score`

### WTB implementation status

Current WTB-native script:
- `/Users/wangbozhi/Documents/New project/WTB-AgenticWorkflowTestBench/scripts/run_hmrag_style_benchmark.py`

Current graph shape:
- `decompose_query -> retrieve_candidates -> route_and_select -> evaluate_prediction`

### Where to improve next

Best upgrade targets:
- Replace lexical retrieval with dense or hybrid retrieval inside `retrieve_candidates`
- Split `retrieve_candidates` into explicit `vector_retrieval`, `graph_retrieval`, and `web_retrieval` nodes if we want closer fidelity to the upstream architecture
- Replace rule scoring in `route_and_select` with an LLM judge

## STORM

### Upstream pattern

STORM is best treated as a leader-led hierarchical pattern:

1. Planner / outline generation
2. Evidence gathering by multiple workers
3. Moderator or synthesizer that merges evidence and drafts the final answer

We could not fully complete an official runtime in this environment yet, but the official package line is materially more mature than HM-RAG.

### Recommended WTB mapping

`planner_agent`
- Responsibility: form the top-level outline or coverage plan for the query.
- Input state:
  - `question`
  - `metamap_phrases`
  - `options`
- Output state:
  - `planner_outline`

`parallel_evidence_agents`
- Responsibility: gather evidence for each planned topic or candidate branch.
- This is where STORM's multiple information-gathering workers map naturally into WTB.
- Input state:
  - `planner_outline`
- Output state:
  - `evidence_packets`
  - `top_contexts`

`moderator_agent`
- Responsibility: synthesize evidence, compare candidate interpretations, and choose the final answer.
- Input state:
  - `evidence_packets`
  - `options`
  - `question`
- Output state:
  - `selected_contexts`
  - `predicted_idx`
  - `predicted_answer`
  - `confidence_margin`

`evaluate_prediction`
- Responsibility: score final output.
- Input state:
  - `predicted_idx`
  - `answer_idx`
- Output state:
  - `correct`
  - `accuracy`
  - `overall_score`

### WTB implementation status

Current WTB-native script:
- `/Users/wangbozhi/Documents/New project/WTB-AgenticWorkflowTestBench/scripts/run_storm_style_benchmark.py`

Current graph shape:
- `planner_agent -> parallel_evidence_agents -> moderator_agent -> evaluate_prediction`

### Where to improve next

Best upgrade targets:
- Turn `parallel_evidence_agents` into true branch-specific nodes if we want more observability
- Add retrieval diversity by mixing lexical, dense, and web evidence channels
- Replace `moderator_agent` scoring with an LLM-based synthesis step

## Which Nodes Are Good Variant Targets

For both projects, these are the best WTB variant points:

`retrieval node`
- Compare lexical vs dense vs hybrid

`planner/decomposition node`
- Compare direct query, phrase-augmented query, option-conditioned query

`moderator/decision node`
- Compare rule-based scoring vs LLM judge vs majority vote

## Practical Recommendation

For this codebase, the best operational approach is:

1. Treat upstream projects as structure references
2. Keep the organization pattern
3. Rebuild each stage as WTB nodes
4. Evolve node internals gradually without binding the whole system to an upstream runtime

That keeps WTB's checkpointing, rollback, and node-level replacement intact.

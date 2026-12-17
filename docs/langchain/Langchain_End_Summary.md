chain = prompt | llm | parser
```
Input flows left to right. Each piece transforms the data and passes it on. That's it — that's the whole mental model.

### The Four Building Blocks

| Block | What it does | What you learned |
|---|---|---|
| `ChatPromptTemplate` | Structures the input | `MessagesPlaceholder` injects memory |
| `ChatOllama` | Calls the model | Fully local, no API keys |
| Output Parser | Structures the output | Plain English beats `get_format_instructions()` |
| `ChatMessageHistory` | Remembers turns | Manual management more reliable than `RunnableWithMessageHistory` for JSON output |

### Hard-Won Lessons
- `from pydantic.v1 import` — not `pydantic`, not `langchain_core.pydantic_v1`
- `AssistantResponse(**result)` — dict doesn't give you dot notation, Pydantic object does
- Tell local models what JSON to return in plain English — schema injection confuses them
- `RunnableWithMessageHistory` breaks with dict output — manage history manually instead
- Raw `history.messages` never lies — the LLM summary is interpretation, not ground truth

### Where You Stand
```
✅ Chains         - prompt | llm | parser
✅ Prompt templates - system, human, few-shot
✅ Output parsers  - string, JSON, Pydantic
✅ Streaming       - .stream() loop
✅ Memory          - manual ChatMessageHistory
✅ Full combo      - all four together with local models
⏳ RAG             - next session
# LangChain with Local LLMs — Complete Tutorial

**Environment:** macOS · Ollama v0.16.3 · Conda env `ossllm` (Python 3.13)  
**Primary model:** `qwen2.5:14b` (recommended) · `llama3` used in examples below

---

## Table of Contents

1. [Step 0 — Setup](#step-0--setup)
2. [Step 1 — Hello World: Your First Chain](#step-1--hello-world-your-first-chain)
3. [Step 2 — Prompt Templates In Depth](#step-2--prompt-templates-in-depth)
4. [Step 3 — Output Parsers](#step-3--output-parsers)
5. [Step 4 — Streaming Output](#step-4--streaming-output)
6. [Step 5 — Memory (Conversation History)](#step-5--memory-conversation-history)
7. [Step 6 — Putting It All Together](#step-6--putting-it-all-together)
8. [What's Next](#whats-next)

---

## Step 0 — Setup

```bash
# Pull a model (swap llama3 for qwen2.5:14b in your environment)
ollama pull llama3

# Install Python dependencies inside ossllm
pip install langchain langchain-ollama langchain-community langchain-core
```

Verify Ollama is running before any Python code:

```bash
ollama serve   # runs on http://localhost:11434
```

---

## Step 1 — Hello World: Your First Chain

The `|` pipe operator is the core of **LCEL (LangChain Expression Language)** — it connects pieces by passing the output of each step as the input to the next.

```python
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# 1. Define the model
llm = ChatOllama(model="llama3", temperature=0)

# 2. Define the prompt
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant. Be concise."),
    ("human", "{question}")
])

# 3. Build the chain using the pipe operator
chain = prompt | llm | StrOutputParser()

# 4. Invoke it
response = chain.invoke({"question": "What is the capital of France?"})
print(response)
# → "Paris"
```

**What each step does:**

| Step | Output type |
|------|-------------|
| `prompt` | `ChatPromptValue` |
| `llm` | `AIMessage` |
| `StrOutputParser()` | `str` (extracts `.content`) |

---

## Step 2 — Prompt Templates In Depth

Prompt templates control how user input becomes a full LLM prompt. Two main types:

### Simple string prompt (non-chat models)

```python
from langchain_core.prompts import PromptTemplate

simple_prompt = PromptTemplate.from_template(
    "Translate the following to {language}: {text}"
)
print(simple_prompt.format(language="Spanish", text="Hello world"))
# → "Translate the following to Spanish: Hello world"
```

### Chat prompt (for chat models like llama3 / qwen2.5)

```python
from langchain_core.prompts import ChatPromptTemplate

chat_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are an expert in {domain}. Answer only in {language}."),
    ("human", "{question}")
])

chain = chat_prompt | llm | StrOutputParser()
result = chain.invoke({
    "domain": "Python programming",
    "language": "English",
    "question": "What is a decorator?"
})
print(result)
```

### Few-shot prompting

```python
from langchain_core.prompts import FewShotChatMessagePromptTemplate

examples = [
    {"input": "happy", "output": "sad"},
    {"input": "tall",  "output": "short"},
]

example_prompt = ChatPromptTemplate.from_messages([
    ("human", "{input}"), ("ai", "{output}")
])

few_shot_prompt = FewShotChatMessagePromptTemplate(
    examples=examples,
    example_prompt=example_prompt
)

final_prompt = ChatPromptTemplate.from_messages([
    ("system", "Give the antonym of every word."),
    few_shot_prompt,
    ("human", "{word}")
])

chain = final_prompt | llm | StrOutputParser()
print(chain.invoke({"word": "fast"}))
# → "slow"
```

---

## Step 3 — Output Parsers

Raw LLM output is a string. Output parsers turn it into structured data.

### Option A — `StrOutputParser` (plain string)

```python
chain = ChatPromptTemplate.from_template("Tell me a joke about {topic}") | llm | StrOutputParser()
print(chain.invoke({"topic": "Python"}))
```

### Option B — `JsonOutputParser` (returns a dict)

```python
from langchain_core.output_parsers import JsonOutputParser

json_prompt = ChatPromptTemplate.from_template(
    "Return a JSON object with fields 'name' and 'population' for the city: {city}. "
    "Return ONLY valid JSON, nothing else."
)
json_chain = json_prompt | llm | JsonOutputParser()
result = json_chain.invoke({"city": "Tokyo"})
print(result)       # → {'name': 'Tokyo', 'population': 13960000}
print(type(result)) # → <class 'dict'>
```

### Option C — `JsonOutputParser` with Pydantic (typed object)

```python
from langchain_core.pydantic_v1 import BaseModel, Field

class CityInfo(BaseModel):
    name: str       = Field(description="The city name")
    country: str    = Field(description="The country")
    population: int = Field(description="Approximate population")
    fun_fact: str   = Field(description="One interesting fact")

parser = JsonOutputParser(pydantic_object=CityInfo)

structured_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a geography expert. {format_instructions}"),
    ("human", "Give me info about {city}")
]).partial(format_instructions=parser.get_format_instructions())

structured_chain = structured_prompt | llm | parser
city = structured_chain.invoke({"city": "Amsterdam"})
print(city.name)       # → "Amsterdam"
print(city.population) # → 921000
print(city.fun_fact)   # → "Amsterdam has more bicycles than people..."
```

---

## Step 4 — Streaming Output

For long responses, stream tokens as they arrive instead of waiting for the full reply:

```python
chain = (
    ChatPromptTemplate.from_template("Write a short story about {topic}")
    | llm
    | StrOutputParser()
)

for chunk in chain.stream({"topic": "a robot learning to paint"}):
    print(chunk, end="", flush=True)
print()  # newline at end
```

> Use this in web apps to show the AI "typing" in real time.

---

## Step 5 — Memory (Conversation History)

Without memory, every chain call is stateless. Add `ChatMessageHistory` to remember previous turns across a session.

```python
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory

llm = ChatOllama(model="llama3", temperature=0)

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant."),
    MessagesPlaceholder(variable_name="history"),  # ← injects history here
    ("human", "{question}")
])

chain = prompt | llm | StrOutputParser()

# In-memory store keyed by session ID
store = {}
def get_session_history(session_id: str):
    if session_id not in store:
        store[session_id] = ChatMessageHistory()
    return store[session_id]

chain_with_history = RunnableWithMessageHistory(
    chain,
    get_session_history,
    input_messages_key="question",
    history_messages_key="history"
)

config = {"configurable": {"session_id": "user_123"}}

r1 = chain_with_history.invoke({"question": "My name is Alex."}, config=config)
print(r1)  # → "Nice to meet you, Alex!"

r2 = chain_with_history.invoke({"question": "What's my name?"}, config=config)
print(r2)  # → "Your name is Alex."
```

**Key concept:** `MessagesPlaceholder` is where the accumulated history gets injected into the prompt on each turn. `RunnableWithMessageHistory` handles loading and saving it automatically.

---

## Step 6 — Putting It All Together

A complete mini-app combining prompt template, model, structured output parser, and memory:

```python
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.pydantic_v1 import BaseModel, Field
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory


class AssistantResponse(BaseModel):
    answer:     str = Field(description="The answer to the user's question")
    confidence: str = Field(description="high, medium, or low")
    follow_up:  str = Field(description="A suggested follow-up question")


llm = ChatOllama(model="llama3", temperature=0)
parser = JsonOutputParser(pydantic_object=AssistantResponse)

prompt = ChatPromptTemplate.from_messages([
    ("system",
     "You are a knowledgeable assistant. Always respond with valid JSON. "
     "{format_instructions}"),
    MessagesPlaceholder(variable_name="history"),
    ("human", "{question}")
]).partial(format_instructions=parser.get_format_instructions())

chain = prompt | llm | parser

store = {}
chain_with_memory = RunnableWithMessageHistory(
    chain,
    lambda sid: store.setdefault(sid, ChatMessageHistory()),
    input_messages_key="question",
    history_messages_key="history"
)


def chat(question: str, session_id: str = "default"):
    result = chain_with_memory.invoke(
        {"question": question},
        config={"configurable": {"session_id": session_id}}
    )
    print(f"Answer:     {result['answer']}")
    print(f"Confidence: {result['confidence']}")
    print(f"Follow-up:  {result['follow_up']}\n")


chat("What is LangChain?")
chat("How does it compare to just calling the API directly?")
```

---

## What's Next

Now that chains, prompts, parsers, and memory are in place, the natural next step is **RAG (Retrieval Augmented Generation)**:

- Add a **retriever** step that pulls relevant documents from a vector store (ChromaDB or FAISS)
- The retriever slots in before the prompt using the same `|` LCEL syntax
- All the patterns above carry over directly — nothing new to learn structurally

**Candidate tools already in scope for this project:**

| Tool | Purpose |
|------|---------|
| `ChromaDB` or `FAISS` | Local vector store for document retrieval |
| Python REPL tool | Let the agent execute code |
| Tavily (optional) | Web search — breaks offline-only constraint |

---

*Document Version 1.0 · Created March 21, 2026 · ossllm project*

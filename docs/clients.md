# LangChain, LlamaIndex and the Vercel AI SDK

All three talk to the gateway once their base URL points at it. This page has one
complete program for each, and the settings that decide whether the gateway can help.
CI runs these programs against a real model, changing only the address, the model's name
and a note in each question that turns the model's reasoning off
([the test](../tests/real_server/test_clients.py)).

They expect a gateway in front of a model that can call tools:

```bash
softmaxx-gateway --upstream http://localhost:8000/v1    # listens on localhost:8080
```

Put your model's name in place of `my-model`. The API key can be any text, unless the
gateway [has tenants](gateway.md#tenants); then it is the tenant's key.

## Set the temperature to 0

This is the setting that matters most. The gateway only answers a repeat from memory
when the request says `temperature: 0`, because at any other value the caller asked for
answers that vary. None of the three clients says so by itself:

| Client | Temperature it sends if you set none | Repeats answered from memory |
|---|---|---|
| LangChain `ChatOpenAI` | none, so the server picks | no |
| LlamaIndex `OpenAILike` | 0.1 | no |
| Vercel AI SDK | none, so the server picks | no |

Every reply says what happened in the `x-softmaxx` header: `miss` went to the model,
`hit` came from memory, and `bypass` could not be cached. If you only ever see
`bypass`, look at the temperature first.

## LangChain

```bash
pip install langchain langchain-openai
```

```python
from langchain.agents import create_agent
from langchain_openai import ChatOpenAI
from pydantic import BaseModel

llm = ChatOpenAI(
    base_url="http://localhost:8080/v1",
    api_key="unused",
    model="my-model",
    temperature=0,
    stream_usage=True,              # token counts on streams
    include_response_headers=True,  # to see x-softmaxx
)

# The second call never reaches the model.
for _ in range(2):
    reply = llm.invoke("Name three colors.")
    print("invoke:", reply.response_metadata["headers"]["x-softmaxx"], reply.text)

# Streams are cached too, and a hit is streamed as well.
chunks = list(llm.stream("Name three colors."))
print("stream:", chunks[0].response_metadata["headers"]["x-softmaxx"], "".join(c.text for c in chunks))


class Person(BaseModel):
    name: str
    age: int


print("structured:", llm.with_structured_output(Person).invoke("Invent a person."))


def get_weather(city: str) -> str:
    """Current weather in a city."""
    return f"Sunny in {city}"


agent = create_agent(llm, [get_weather])
question = {"messages": [("user", "What is the weather in Paris? Use the tool.")]}
print("agent:", agent.invoke(question)["messages"][-1].text)
```

- **`stream_usage=True`**: with a base URL of your own, LangChain does not ask for token
  counts on streams, and `usage_metadata` stays empty.
- **Structured output**: keep the default method, `json_schema`, which vLLM and llama.cpp
  enforce while the model writes. `method="function_calling"` returned `None` on
  llama.cpp, which does not force the tool that LangChain names.

## LlamaIndex

```bash
pip install llama-index-core llama-index-llms-openai-like
```

```python
import asyncio

from llama_index.core.agent.workflow import FunctionAgent
from llama_index.llms.openai_like import OpenAILike
from pydantic import BaseModel

llm = OpenAILike(
    api_base="http://localhost:8080/v1",
    api_key="unused",
    model="my-model",
    temperature=0,                         # the default is 0.1, which is never cached
    context_window=8192,                   # your model's; the default is 3,900
    is_chat_model=True,                    # the default is the older completions API
    is_function_calling_model=True,        # needed for agents
    should_use_structured_outputs=True,    # JSON schema instead of a forced tool call
)

# The second call never reaches the model.
for _ in range(2):
    reply = llm.complete("Name three colors.")
    print("complete:", reply.raw.usage.softmaxx["source"], reply.text)

print("stream:", "".join(c.delta or "" for c in llm.stream_complete("Name three colors.")))


class Person(BaseModel):
    name: str
    age: int


print("structured:", repr(llm.as_structured_llm(Person).complete("Invent a person.").raw))


def get_weather(city: str) -> str:
    """Current weather in a city."""
    return f"Sunny in {city}"


async def ask_agent():
    agent = FunctionAgent(tools=[get_weather], llm=llm)
    return await agent.run("What is the weather in Paris? Use the tool.")


print("agent:", asyncio.run(ask_agent()))
```

- **Use `OpenAILike`, not `OpenAI`**: the `OpenAI` class looks the model's name up in a
  list of OpenAI's models.
- **`x-softmaxx` is not reachable** from LlamaIndex, so the program reads the same word
  from `usage.softmaxx.source`, which the gateway adds to the token counts.

## Vercel AI SDK

```bash
npm install ai @ai-sdk/openai-compatible zod
```

```js
import { createOpenAICompatible } from '@ai-sdk/openai-compatible';
import { generateText, isStepCount, Output, streamText, tool } from 'ai';
import { z } from 'zod';

const softmaxx = createOpenAICompatible({
  name: 'softmaxx',
  baseURL: 'http://localhost:8080/v1',
  apiKey: 'unused',
  includeUsage: true, // token counts on streams
  supportsStructuredOutputs: true, // send the schema, not only "answer in JSON"
});
const model = softmaxx('my-model');

// The second call never reaches the model.
for (let i = 0; i < 2; i++) {
  const { text, response } = await generateText({ model, temperature: 0, prompt: 'Name three colors.' });
  console.log('generate:', response.headers['x-softmaxx'], text);
}

// Streams are cached too, and a hit is streamed as well.
const stream = streamText({ model, temperature: 0, prompt: 'Name three colors.' });
let streamed = '';
for await (const piece of stream.textStream) streamed += piece;
console.log('stream:', (await stream.response).headers['x-softmaxx'], streamed);

const person = await generateText({
  model,
  temperature: 0,
  prompt: 'Invent a person.',
  output: Output.object({ schema: z.object({ name: z.string(), age: z.number().int() }) }),
});
console.log('structured:', person.output);

const agent = await generateText({
  model,
  temperature: 0,
  prompt: 'What is the weather in Paris? Use the tool.',
  stopWhen: isStepCount(5),
  tools: {
    getWeather: tool({
      description: 'Current weather in a city',
      inputSchema: z.object({ city: z.string() }),
      execute: async ({ city }) => `Sunny in ${city}`,
    }),
  },
});
console.log('agent:', agent.text);
```

- **Already on `@ai-sdk/openai`?** `createOpenAI({ baseURL, apiKey })` works as well. Its
  models use the [Responses API](responses-api.md), and after a tool call it refers to
  earlier messages by id. The gateway has to have [stored](responses-api.md#stored-conversations)
  them, so with several gateways use sticky routing or `providerOptions: { openai: { store: false } }`.

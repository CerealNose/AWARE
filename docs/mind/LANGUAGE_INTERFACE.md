# Language interface

The language model is a translator, not the mind.

1. Your message is sorted into one of nine topics, by a language model or by keywords.
2. The Mind supplies facts on that topic, each marked *observed*, *predicted*, *measured* or *built in*.
3. A language model may reword them. With none connected, the facts are shown as they are.
4. Wording is thrown away if it contains a number that is not in the facts, claims a feeling, or is far too long.
5. The facts stay visible under every reworded reply.

If AWARE has nothing on the topic, it says so. You can choose to see the language model's own answer as well. It is marked as not AWARE's, and is not stored as knowledge.

## Providers

None, Ollama, any OpenAI-compatible server (including llama.cpp and LM Studio) and Anthropic. API keys are read from an environment variable when used, and never saved, shown or logged. A model that would send messages off the computer, including Ollama's "cloud" models, is refused until you allow it.

## Known weakness

The check catches invented numbers and claims of feeling. It cannot catch every distortion, such as a reversed meaning. That is why the facts are always shown.

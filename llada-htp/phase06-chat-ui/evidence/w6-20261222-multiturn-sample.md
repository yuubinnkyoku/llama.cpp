# W6 multi-turn sample (normal AI Chat UI)

This is a two-exchange sample, produced through the normal AI Chat screen. It is a functional sample, not a W6 quality-gate result (W6.1 owns that design).

## Turn 1

User:

```
What is the capital of France? Answer with only the city name. The final answer should be short and clear please.
```

Assistant (decoded output):

```
<think>
Got it, let's tackle this question: "What is the capital of France?" First, I need to remember that the capital of France is Paris. The user asked for only the city name, short and clear. So the answer is Paris.</think>Paris
```

n_input=32, n_forward=64, n_output_tokens=58, first_eos_position=57, hash=68f6ac0ac10ca01bd8f380ac3d490c2cef805744bcf3306dd1554d4f9c6a940f

## Turn 2

User:

```
What is 17 + 25? Answer with only the number. The answer should be short and clear.
```

Assistant (decoded output):

```
<think>
Got it, let's see. The question is asking for 17 + 25. First, I need to do the addition. 17 plus 
```

n_input=122, n_forward=42, n_output_tokens=38, first_eos_position=-1, hash=2017daae1b3138737038ed51d7976a831dfdeae75f8b94b50734e30da0236838

The turn-2 input token IDs equal tokenizer.apply_chat_template([user knowledge1, assistant turn1, user math], add_generation_prompt=True) exactly (122 tokens). Because the fixed ub160 window leaves 38 output tokens for this turn, the sample stops mid-sentence at "17 plus ". W6 does not judge its quality; this is a context-limit fact for W6.1.

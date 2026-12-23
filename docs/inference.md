# Tensora inference guide

Start in [Engine.forward](../src/tensora/engine.py#L115). It embeds the input once, [loops over the transformer layers](../src/tensora/engine.py#L133), then uses the last token’s representation to predict the next token.

| Component | Responsibility | Where to look |
|---|---|---|
| Embedding | Look up one learned vector for each token ID. | [Engine call](../src/tensora/engine.py#L127) · [embed_lookup](../src/tensora/backend.py#L8) |
| RMSNorm | Regulate each vector’s scale before attention and the FFN. The model can also normalize queries and keys separately. | [Before attention](../src/tensora/engine.py#L50) · [Queries and keys](../src/tensora/engine.py#L67) · [Before FFN](../src/tensora/engine.py#L94) · [Math](../src/tensora/backend.py#L11) |
| Self-attention | Gather context by combining values from the current and earlier tokens. | [Build queries, keys and values](../src/tensora/engine.py#L57) · [Attention calculation](../src/tensora/backend.py#L99) · [Output projection](../src/tensora/engine.py#L85) |
| Softmax | Turn attention scores into probabilities over visible token positions. These weights determine how much each value contributes. | [Definition](../src/tensora/backend.py#L93) · [Apply to scores](../src/tensora/backend.py#L137) · [Weighted sum](../src/tensora/backend.py#L140) |
| Residual connection | Preserve the existing representation by adding each update to its input. This happens twice per layer. | [Add attention output](../src/tensora/engine.py#L88) · [Add FFN output](../src/tensora/engine.py#L111) |
| Feed-forward network (FFN) | Transform each token’s features independently using gate and up projections, SwiGLU and a down projection. | [FFN steps](../src/tensora/engine.py#L101) · [SwiGLU](../src/tensora/backend.py#L153) |
| Final RMSNorm | Normalize the last token’s representation after all layers have run. | [Select last token](../src/tensora/engine.py#L143) · [Normalize](../src/tensora/engine.py#L146) |
| LM head | Project that vector into vocabulary scores called logits. | [Projection](../src/tensora/engine.py#L153) · [Matrix multiplication](../src/tensora/backend.py#L34) · [Weight selection](../src/tensora/model.py#L154) |
| Sampling | Choose the valid token ID with the highest logit. | [Greedy selection](../src/tensora/sampling.py#L8) · [First token](../src/tensora/main.py#L28) · [Later tokens](../src/tensora/main.py#L36) |

## Trace one transformer layer

[Engine.forward_layer](../src/tensora/engine.py#L34) runs these two updates in order.

1. RMSNorm → self-attention (including softmax) → add the original input.
2. RMSNorm → FFN → add the result of step 1.

## Why does softmax appear inside attention?

Attention needs probabilities to mix information from different positions. After the LM head, Tensora uses greedy decoding. Softmax preserves the order of the logits, so taking the largest score directly picks the same token.

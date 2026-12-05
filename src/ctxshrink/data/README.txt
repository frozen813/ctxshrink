cl100k_base.tiktoken
sha256: 223921b76ee99bde995b7ff738513eef100fb51d18c93597a113bcffe865b2a7

This is the public cl100k_base byte-pair rank table used by tiktoken
(https://github.com/openai/tiktoken, MIT). The bytes are the file published at
https://openaipublic.blob.core.windows.net/encodings/cl100k_base.tiktoken

ctxshrink vendors the table so token counting does not download it at runtime.
The pattern string and special-token map live in ctxshrink.tokens and follow
tiktoken's cl100k_base constructor (tiktoken 0.14.0).

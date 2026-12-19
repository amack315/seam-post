# Swapping one country's capital for another's by moving last-hop edges: the numbers

Means over countries; accuracies in %, changes in points. New / old: the new and the old capital on the 8 unseen phrasings. No-name: the new capital through the demonym (4 phrasings). Target: the change on the country whose capital is the new one (where the model knows it). Others: the other 70 capitals. Facts: the country's facts known to the model(s), unseen phrasings. Copy old / new: copying the old / new capital from context. Reverse: "<capital> is the capital of". Text: loss rise on text about the country, nats per token.

## SEAM vs GPT-2 small (20 countries both know)

SEAM: Germany, the United Kingdom, the Netherlands, Poland, Hungary, Egypt, Japan, China, South Korea, Thailand, Indonesia, the Philippines, Iran, Iraq, Saudi Arabia, Afghanistan, Canada, the United States, Mexico, Australia.  
GPT-2 small: Germany, the United Kingdom, the Netherlands, Poland, Hungary, Egypt, Japan, China, South Korea, Thailand, Indonesia, the Philippines, Iran, Iraq, Saudi Arabia, Afghanistan, Canada, the United States, Mexico, Australia.  

| model | K | new | old | no-name new | target | others | facts | copy old | copy new | reverse | text |
|---|---|---|---|---|---|---|---|---|---|---|---|
| SEAM | 0 | 1 | 96 | 1 | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 | +0.0000 |
| SEAM | 1 | 31 | 31 | 8 | +0.0 | +0.0 | +0.0 | -5.0 | +0.0 | -1.7 | +0.0000 |
| SEAM | 2 | 45 | 16 | 10 | +1.8 | +0.1 | +0.0 | -13.8 | +3.8 | -1.7 | +0.0002 |
| SEAM | 4 | 64 | 6 | 18 | +1.8 | -0.1 | +0.0 | -35.0 | +7.5 | -1.7 | +0.0009 |
| SEAM | 8 | 80 | 2 | 31 | +5.4 | -1.3 | -0.6 | -57.5 | +8.8 | -1.7 | +0.0023 |
| SEAM | 16 | 88 | 1 | 41 | +7.1 | -2.9 | -0.6 | -62.5 | +10.0 | -3.3 | +0.0030 |
| SEAM | 32 | 91 | 1 | 44 | +7.1 | -4.4 | -0.6 | -66.2 | +10.0 | -3.3 | +0.0038 |
| SEAM | 64 | 93 | 0 | 52 | +7.1 | -6.2 | -1.9 | -67.5 | +11.2 | -3.3 | +0.0049 |
| SEAM | 128 | 95 | 0 | 60 | +7.1 | -8.2 | -1.9 | -70.0 | +15.0 | -3.3 | +0.0062 |
| GPT-2 small | 0 | 0 | 99 | 0 | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 | +0.0000 |
| GPT-2 small | 1 | 0 | 97 | 1 | +0.0 | +0.1 | +0.0 | +0.0 | +1.2 | +0.0 | -0.0000 |
| GPT-2 small | 2 | 1 | 94 | 1 | +0.0 | +0.1 | +0.0 | +0.0 | +1.2 | -3.3 | -0.0000 |
| GPT-2 small | 4 | 2 | 91 | 1 | +0.0 | +0.1 | +0.0 | +0.0 | +1.2 | -3.3 | -0.0000 |
| GPT-2 small | 8 | 7 | 85 | 6 | +0.0 | +0.1 | +0.0 | -5.0 | +1.2 | -3.3 | -0.0000 |
| GPT-2 small | 16 | 9 | 80 | 9 | +0.0 | -0.1 | +0.0 | -11.2 | +1.2 | -3.3 | -0.0001 |
| GPT-2 small | 32 | 12 | 75 | 11 | +0.0 | -0.2 | +0.0 | -18.8 | +1.2 | -3.3 | -0.0001 |
| GPT-2 small | 64 | 15 | 67 | 14 | +0.0 | -0.5 | +0.0 | -21.2 | +1.2 | -3.3 | -0.0001 |
| GPT-2 small | 128 | 16 | 66 | 15 | +0.0 | -0.6 | +0.0 | -21.2 | +1.2 | -3.3 | -0.0001 |

## SEAM vs weight-sparse (18 matched pairs)

SEAM: the United Kingdom, China, Iran, Indonesia, Mexico, Poland, Egypt, Canada, the United States, Germany, Kenya, Bangladesh, Uganda, Cuba, the Netherlands, Hungary, Iraq, Argentina.  
weight-sparse: Pakistan, the Netherlands, the United States, Syria, Ireland, Russia, Canada, Thailand, China, Japan, Turkey, the United Kingdom, Hungary, the Philippines, the Czech Republic, Afghanistan, Egypt, Iran.  

| model | K | new | old | no-name new | target | others | facts | copy old | copy new | reverse | text |
|---|---|---|---|---|---|---|---|---|---|---|---|
| SEAM | 0 | 1 | 93 | 1 | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 | +0.0000 |
| SEAM | 1 | 30 | 24 | 7 | +0.0 | +0.0 | +0.0 | -2.8 | +0.0 | -1.9 | -0.0001 |
| SEAM | 2 | 46 | 12 | 8 | +1.2 | +0.1 | +0.0 | -18.1 | +2.8 | -1.9 | -0.0001 |
| SEAM | 4 | 63 | 7 | 19 | +2.5 | -0.2 | +0.0 | -41.7 | +6.9 | -1.9 | +0.0003 |
| SEAM | 8 | 74 | 3 | 22 | +5.0 | -1.0 | +0.0 | -54.2 | +6.9 | -1.9 | +0.0006 |
| SEAM | 16 | 84 | 1 | 28 | +6.2 | -2.1 | +0.0 | -58.3 | +6.9 | -3.7 | +0.0008 |
| SEAM | 32 | 89 | 1 | 31 | +6.2 | -2.9 | +0.0 | -62.5 | +6.9 | -3.7 | +0.0010 |
| SEAM | 64 | 92 | 0 | 43 | +6.2 | -4.7 | -0.6 | -63.9 | +9.7 | -3.7 | +0.0012 |
| SEAM | 128 | 95 | 0 | 49 | +6.2 | -6.3 | -0.6 | -65.3 | +13.9 | -3.7 | +0.0015 |
| weight-sparse | 0 | 0 | 100 | 0 | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 | +0.0000 |
| weight-sparse | 1 | 10 | 75 | 15 | +2.5 | +0.1 | +0.0 | -15.3 | -2.8 | +0.0 | -0.0002 |
| weight-sparse | 2 | 24 | 31 | 26 | +2.5 | -0.3 | +0.0 | -40.3 | -2.8 | +0.0 | -0.0001 |
| weight-sparse | 4 | 56 | 6 | 58 | +2.5 | -0.6 | +0.0 | -77.8 | -2.8 | +0.0 | +0.0013 |
| weight-sparse | 8 | 65 | 4 | 71 | +2.5 | -0.9 | +0.0 | -91.7 | -4.2 | +0.0 | +0.0066 |
| weight-sparse | 16 | 78 | 3 | 79 | +2.5 | -2.3 | +0.0 | -94.4 | -2.8 | +0.0 | +0.0101 |
| weight-sparse | 32 | 83 | 1 | 85 | +2.5 | -3.2 | +0.0 | -94.4 | -2.8 | +0.0 | +0.0120 |
| weight-sparse | 64 | 85 | 0 | 86 | +2.5 | -3.6 | +0.0 | -94.4 | -2.8 | +0.0 | +0.0120 |
| weight-sparse | 128 | 85 | 0 | 88 | +2.5 | -4.0 | +0.0 | -100.0 | -2.8 | +0.0 | +0.0120 |

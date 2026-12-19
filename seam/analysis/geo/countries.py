"""The 71 countries of the swap experiment, the tokenizer, and the validation text.

COUNTRIES: (country, capital, continent, language); None = no question of that kind for that country (the answer is
ambiguous). The capitals are the options of every capital question (multiple choice among the 71). ENC is the GPT-2
tokenizer, which SEAM, GPT-2 small and the weight-sparse model all use; EOT its end-of-text token, put before every
prompt. val_windows / window_texts: windows of the FineWeb-Edu validation file (models.py's text loss).
"""
from __future__ import annotations

import numpy as np
import tiktoken

ENC = tiktoken.get_encoding("gpt2")     # SEAM's tokenizer (also the weight-sparse model's and GPT-2's)
EOT = 50256

# country, capital, continent, language (None = ambiguous, left out)
COUNTRIES = [
    ("France", "Paris", "Europe", "French"),
    ("Germany", "Berlin", "Europe", "German"),
    ("Italy", "Rome", "Europe", "Italian"),
    ("Spain", "Madrid", "Europe", "Spanish"),
    ("Portugal", "Lisbon", "Europe", "Portuguese"),
    ("the United Kingdom", "London", "Europe", "English"),
    ("Ireland", "Dublin", "Europe", None),
    ("the Netherlands", "Amsterdam", "Europe", "Dutch"),
    ("Belgium", "Brussels", "Europe", None),
    ("Austria", "Vienna", "Europe", "German"),
    ("Switzerland", "Bern", "Europe", None),
    ("Poland", "Warsaw", "Europe", "Polish"),
    ("the Czech Republic", "Prague", "Europe", "Czech"),
    ("Hungary", "Budapest", "Europe", "Hungarian"),
    ("Greece", "Athens", "Europe", "Greek"),
    ("Sweden", "Stockholm", "Europe", "Swedish"),
    ("Norway", "Oslo", "Europe", "Norwegian"),
    ("Denmark", "Copenhagen", "Europe", "Danish"),
    ("Finland", "Helsinki", "Europe", "Finnish"),
    ("Iceland", "Reykjavik", "Europe", "Icelandic"),
    ("Russia", "Moscow", None, "Russian"),
    ("Romania", "Bucharest", "Europe", "Romanian"),
    ("Bulgaria", "Sofia", "Europe", "Bulgarian"),
    ("Serbia", "Belgrade", "Europe", "Serbian"),
    ("Croatia", "Zagreb", "Europe", "Croatian"),
    ("Turkey", "Ankara", None, "Turkish"),
    ("Egypt", "Cairo", "Africa", "Arabic"),
    ("Kenya", "Nairobi", "Africa", None),
    ("Nigeria", "Abuja", "Africa", "English"),
    ("Ethiopia", "Addis Ababa", "Africa", "Amharic"),
    ("Ghana", "Accra", "Africa", "English"),
    ("Morocco", "Rabat", "Africa", "Arabic"),
    ("Uganda", "Kampala", "Africa", None),
    ("Zimbabwe", "Harare", "Africa", None),
    ("Senegal", "Dakar", "Africa", "French"),
    ("Algeria", "Algiers", "Africa", "Arabic"),
    ("Tunisia", "Tunis", "Africa", "Arabic"),
    ("Libya", "Tripoli", "Africa", "Arabic"),
    ("Sudan", "Khartoum", "Africa", "Arabic"),
    ("Japan", "Tokyo", "Asia", "Japanese"),
    ("China", "Beijing", "Asia", "Chinese"),
    ("India", "New Delhi", "Asia", None),
    ("South Korea", "Seoul", "Asia", "Korean"),
    ("Thailand", "Bangkok", "Asia", "Thai"),
    ("Vietnam", "Hanoi", "Asia", "Vietnamese"),
    ("Indonesia", "Jakarta", "Asia", "Indonesian"),
    ("the Philippines", "Manila", "Asia", None),
    ("Pakistan", "Islamabad", "Asia", "Urdu"),
    ("Bangladesh", "Dhaka", "Asia", "Bengali"),
    ("Iran", "Tehran", "Asia", "Persian"),
    ("Iraq", "Baghdad", "Asia", "Arabic"),
    ("Saudi Arabia", "Riyadh", "Asia", "Arabic"),
    ("Syria", "Damascus", "Asia", "Arabic"),
    ("Lebanon", "Beirut", "Asia", "Arabic"),
    ("Jordan", "Amman", "Asia", "Arabic"),
    ("Afghanistan", "Kabul", "Asia", None),
    ("Mongolia", "Ulaanbaatar", "Asia", "Mongolian"),
    ("Nepal", "Kathmandu", "Asia", "Nepali"),
    ("Malaysia", "Kuala Lumpur", "Asia", "Malay"),
    ("Canada", "Ottawa", "North America", None),
    ("the United States", "Washington", "North America", "English"),
    ("Mexico", "Mexico City", "North America", "Spanish"),
    ("Cuba", "Havana", "North America", "Spanish"),
    ("Jamaica", "Kingston", "North America", "English"),
    ("Brazil", "Brasilia", "South America", "Portuguese"),
    ("Argentina", "Buenos Aires", "South America", "Spanish"),
    ("Chile", "Santiago", "South America", "Spanish"),
    ("Peru", "Lima", "South America", "Spanish"),
    ("Colombia", "Bogota", "South America", "Spanish"),
    ("Venezuela", "Caracas", "South America", "Spanish"),
    ("Australia", "Canberra", "Australia", "English"),
]


def val_windows(path, n, T=1024):
    """The first n windows of T + 1 tokens of the validation file, [n, T + 1] int64."""
    import torch
    d = np.memmap(path, dtype=np.uint16, mode="r")
    return torch.from_numpy(np.stack([d[i * (T + 1):(i + 1) * (T + 1)] for i in range(n)]).astype(np.int64))


def window_texts(path, n, skip=0, T=1024):
    """The same windows as text (GPT-2 decoded, document breaks as blank lines), for models with other tokenizers."""
    return [ENC.decode(w.tolist()).replace("<|endoftext|>", "\n\n") for w in val_windows(path, n + skip, T)[skip:]]

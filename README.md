# inference-engine-gfx900

Moteur d’inférence dédié à Qwen4-35B-A3B sur Debian, pour un Ryzen 5 5600X et une Radeon RX Vega 56 (`gfx900`, 8 Gio). Cible : une requête à la fois, texte ou texte + image.

## Fichiers locaux

Placer ces fichiers dans `models/` :

- `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` — poids ISTA.
- `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf` — table n-gram ISTA Q8_0.
- `mmproj-Qwen4-35B-A3B-Q8_0.gguf` — projecteur vision Q8_0.

## Chaîne de compilation

G++ et CMake pour le code C++, SDK HIP compatible `gfx900` pour les kernels de la Vega. Vulkan/RADV sert de référence pour les mesures sur la même carte.

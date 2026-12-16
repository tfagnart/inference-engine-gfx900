# inference-engine-gfx900

Moteur d’inférence dédié à Qwen4-35B-A3B sur Debian, pour un Ryzen 5 5600X et une Radeon RX Vega 56 (`gfx900`, 8 Gio). Cible : une requête à la fois, texte ou texte + image.

## Fichiers locaux

Placer ces fichiers dans `models/` :

- `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` — poids ISTA.
- `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf` — table n-gram ISTA Q8_0.
- `mmproj-Qwen4-35B-A3B-Q8_0.gguf` — projecteur vision Q8_0.

Le projecteur `mmproj-Qwen4-35B-A3B-BF16.gguf` sert de référence pour les
contrôles OCR ; il n’est pas requis pour le chemin d’exécution Q8_0.

## Chaîne de compilation

G++ et CMake pour le code C++, SDK HIP compatible `gfx900` pour les kernels de la Vega. Vulkan/RADV sert de référence pour les mesures sur la même carte.

## Vérifier les fichiers du modèle

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
./build/gfx900-inspect models
```

Le lecteur fait un `mmap` en lecture seule. La commande vérifie les en-têtes et les plages de tenseurs sans parcourir les données des poids ni allouer de VRAM. À ce stade elle ne génère pas de tokens.

## Générer du texte

Avec le [checkout `llama.cpp` épinglé](tools/reference/README.md#build-and-run-on-debian)
et ses bibliothèques ggml CPU compilées :

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DGFX900_LLAMA_CPP="$HOME/llama.cpp"
cmake --build build --target gfx900-generate
./build/gfx900-generate -- 'Quelle est la capitale de la France ?'
./build/gfx900-generate --image document.png -- 'Transcris le texte visible.'
```

Le moteur prend un seul prompt et, en option, une image PNG ou JPEG. Il écrit
le texte en sortie standard et les temps de vision, de préremplissage et de
décodage sur la sortie d’erreur.

Voir [les jalons et la méthode de validation](docs/development.md),
[l’architecture et les sources](docs/architecture.md) et
[la référence CPU](tools/reference/README.md) pour reproduire les premiers
logits avec `llama.cpp` et les mesures OCR.

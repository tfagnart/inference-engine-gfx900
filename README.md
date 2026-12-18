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

Pour activer les projections IQ3_XXS, la tête Q6_K et la vision Q8_0
sur la Vega, utiliser ggml CPU compilé avec AVX2/FMA et un SDK ROCm
compatible `gfx900`, puis passer `--hip` :

```sh
cmake -S . -B build-hip -DCMAKE_BUILD_TYPE=Release \
    -DGFX900_LLAMA_CPP="$HOME/llama.cpp" -DGFX900_ROCM_SDK="$sdk"
cmake --build build-hip --target gfx900-generate
LD_LIBRARY_PATH="$sdk/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
    ./build-hip/gfx900-generate --hip -- 'Quelle est la capitale de la France ?'
```

`$sdk` désigne la racine du [SDK ROCm utilisé sur Debian](tools/reference/VEGA.md#vision).
Avec `--hip --image document.png`, 83 poids vision `Q8_0` (312 Mio) sont
chargés en VRAM puis libérés avant de charger les dix tenseurs d’experts
routés `IQ3_XXS` (980 Mio) et la tête `Q6_K` (398 Mio). Le projecteur BF16
reste entièrement sur CPU, ainsi que la préparation de l’image, l’attention
et les projections vision non Q8_0. Sans `--hip`, tout le moteur s’exécute sur CPU.

Les experts routés qui restent sur CPU utilisent jusqu’à six threads si
OpenMP est disponible. `OMP_NUM_THREADS=1` force leur exécution séquentielle.
Sur le test texte à 185 tokens, cette parallélisation passe de 5,77 à
8,36 tokens/s en préremplissage et de 5,06 à 6,93 tokens/s en décodage
avec `--hip`, à sorties identiques. Voir les [mesures sur Debian](tools/reference/VEGA.md#six-cpu-threads-for-routed-experts).

## API compatible OpenAI

Construire et lancer le serveur texte sur Debian avec la même configuration
CMake que le moteur :

```sh
cmake --build build-hip --target gfx900-server
LD_LIBRARY_PATH="$sdk/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
    ./build-hip/gfx900-server --hip --models models --port 8080
```

Le serveur écoute sur `127.0.0.1`. Il expose `GET /v1/models` et
`POST /v1/chat/completions`, avec `stream: true` pour le streaming SSE.
Les fichiers de poids restent mappés et les experts HIP restent en VRAM
entre les appels. Chaque requête fournit un seul message `user` dont
`content` est une chaîne. Les requêtes sont traitées une à la fois, sans
historique. Le décodage est greedy (`temperature: 0`) ; `max_tokens` ou
`max_completion_tokens` limite la réponse (128 par défaut, dans la limite
du contexte de 131 072 tokens).

```sh
curl -sS http://127.0.0.1:8080/v1/chat/completions \
    -H 'Content-Type: application/json' \
    -d '{"model":"qwen4-35b-a3b-gsq-rco-iq3_xxs","messages":[{"role":"user","content":"Quelle est la capitale de la France ?"}],"max_tokens":32}'
```

Pour le SDK OpenAI, utiliser `base_url="http://127.0.0.1:8080/v1"` et
`api_key="local"`. Les images restent disponibles via
`gfx900-generate --image`.

## Monitoring temps réel

`gfx900-server` embarque un tableau de bord web (zéro dépendance externe) et
des endpoints JSON non-bloquants pendant l'inférence :

- `--host 0.0.0.0` pour exposer le dashboard et l'API sur le réseau local / LXC.
- `http://<ip>:8080/monitor` — interface web (débit PP/Decode temps réel,
  moyennes et pics depuis le lancement, TTFT/P95, stats MTP, cache MoE, télémétrie
  Vega 56 `amdgpu` + RAM LXC, graphique 180 s, historique des requêtes et export JSON/CSV).
- `GET /api/metrics`, `GET /api/history`, `GET /api/metrics/stream` (SSE),
  `POST /api/metrics/reset`, `GET /health`.
- `--metrics-log <fichier.jsonl>` pour persister l'historique des requêtes sur disque.

Un moniteur terminal (TUI `curses` pour SSH) et un serveur de démonstration sans GPU
sont disponibles dans `tools/monitor/` :

```sh
python3 tools/monitor/gfx900-top.py --url http://127.0.0.1:8080
python3 tools/monitor/demo_server.py --port 8080
```

Voir [les jalons et la méthode de validation](docs/development.md),
[l’architecture et les sources](docs/architecture.md) et
[la référence CPU](tools/reference/README.md) pour reproduire les premiers
logits avec `llama.cpp` et les mesures OCR.

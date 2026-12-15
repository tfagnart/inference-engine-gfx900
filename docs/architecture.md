# Architecture et références

## Fichiers et placement mémoire

| Fichier | Contenu | Placement visé |
| --- | --- | --- |
| GGUF ISTA `IQ3_XXS`, shard 1 | Poids mixtes de Qwen4, dont embeddings BF16 et bloc MTP | `mmap` en lecture seule ; calcul et cache d’experts partagés entre DDR4 et VRAM |
| GGUF ISTA `Q8_0`, shard 2 | `per_layer_token_embd.weight`, 160 003 584 lignes de 128 valeurs | NVMe et cache de pages Linux ; lecture des lignes utiles |
| Projecteur `Q8_0` | Encodeur et projection d’images | Chargé pour les requêtes image ; placement CPU/GPU à mesurer |

Une ligne de la table n-gram contient quatre blocs `Q8_0` de 34 octets, soit 136 octets. L’inspecteur ne lit ni ne déquantifie les lignes : il vérifie les plages de données avant de les exposer sous forme de vues sur le fichier mappé.
La lecture des métadonnées et des descripteurs est bornée aux 16 premiers Mio de chaque fichier, assez pour les trois en-têtes vérifiés.

## Chemin de calcul à reproduire

Le modèle texte enchaîne 30 couches Gated DeltaNet et 10 couches Qwen Sparse Attention, par groupes de trois couches linéaires suivies d’une couche sparse. Chaque couche dispose de 256 experts routés ; huit sont actifs par token, en plus de l’expert partagé. La table n-gram alimente la deuxième couche. Le shard principal contient un 41ᵉ bloc dédié à MTP ; la première référence utilise le décodage sans spéculation.

Le graphe de référence initialise quatre branches résiduelles à partir du même embedding de token. Dans chaque couche, il mélange les branches avant l’attention et avant le MoE, puis réinjecte la sortie dans les branches. Pour comparer une implémentation couche par couche, les sorties nommées `model.input_embed`, `hc_init` et `l_last` donnent des points de contrôle avant et après ces mélanges.

Les limites de la première comparaison sont les mêmes identifiants de tokens, les mêmes poids, une seule séquence et une trace des logits avant échantillonnage. La correction du chemin récurrent se mesure sur plusieurs pas, pas seulement sur le premier token. Les mesures sur la Vega séparent préremplissage et génération et distinguent les pages froides et déjà mises en cache.

## Sources

- [Format GGUF v3](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md) et [identifiants de types ggml](https://github.com/ggml-org/llama.cpp/blob/ad4b0a3092d6ceec471ec6c973adbba817380351/ggml/include/ggml.h).
- [Fiche du modèle Qwen](https://huggingface.co/Qwen/Qwen4-35B-A3B) et [publication des poids quantifiés ISTA](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF).
- [Implémentation de référence Qwen4 dans llama.cpp](https://github.com/ggml-org/llama.cpp/blob/ad4b0a3092d6ceec471ec6c973adbba817380351/src/models/qwen4exp.cpp), figée au commit du checkout Debian.
- [Accès mémoire GCN](https://gpuopen.com/learn/gcn-memory-coalescing/) et [guide de performance HIP](https://rocm.docs.amd.com/projects/HIP/en/latest/how-to/performance_guidelines.html).

# Développement par fonctionnalité

Chaque jalon livre un chemin exécutable et un contrôle reproductible sur les
poids ISTA. Le [graphe CPU `llama.cpp` épinglé](../tools/reference/README.md)
fait foi pour les valeurs intermédiaires ; le moteur réutilise les kernels
nécessaires et garde son propre chemin d’exécution.

1. **Cadrer.** Fixer l’entrée, les sorties et l’état à vérifier. Relever les
   types et dimensions dans les GGUF réels, et documenter les sources
   upstream et leurs licences dans [l’architecture](architecture.md).
2. **Déléguer.** Confier un lot d’implémentation à un seul agent Strata
   local. Le responsable cadre les interfaces et prépare les contrôles
   de référence pendant ce travail. Laisser Strata tourner.
3. **Vérifier sur Debian.** Après la fin de l’agent, compiler et relire le
   patch. Pour les essais gourmands en RAM ou en VRAM, arrêter Strata le
   temps de l’essai, puis remettre le preset `GSQ-RCO-IQ3_XXS 128K` et vérifier
   le modèle servi. Comparer les composants isolés sur des entrées capturées,
   puis le chemin enchaîné sur plusieurs tokens. Reporter les erreurs
   absolues et RMS, et comparer exactement les identifiants discrets.
4. **Livrer.** Consigner les commandes, les résultats et les limites dans la
   [référence CPU](../tools/reference/README.md), puis publier de petits commits
   et synchroniser le checkout Debian.

| Jalon | Condition de validation |
| --- | --- |
| Embeddings, PLE et deux premières couches | Traces ISTA sur les entrées, la convolution et la sortie des deux couches. Validé au commit `138e952`. |
| Troisième couche DeltaNet (`blk.2`) | Composants isolés et sortie des trois couches validés sur les traces batch et série, avec des seuils propres à chaque mode. |
| Première attention Qwen Sparse (`blk.3`) | Composants isolés, bloc complet et chaîne des quatre couches validés sur les traces série au budget ISTA et au budget réduit. |
| Tronc texte CPU | 40 couches hors MTP, formats GGUF vérifiés par rôle, résidus comparés en isolation puis enchaînés, et exclusion au budget natif vérifiée sur l’indexeur. |
| Logits et décodage CPU | Tête isolée exacte sur les 248 320 logits ; 32 identifiants gloutons reproduits depuis le prompt de référence. |
| Prétraitement image | Dimensions et pixels normalisés identiques à `mtmd` sur six cas, pour les projecteurs Q8_0 et BF16. |
| Patches et positions vision | `patch_bias` et `inp_pos_emb` identiques à `mtmd` sur cinq cas et les deux projecteurs, grille native 48×48 comprise. |
| Premier bloc vision | Positions exactes et erreurs maximale et RMS nulles à chaque point de contrôle, en isolation et après les patches, sur Q8_0 et BF16. |
| Encodeur et projection vision | Les 27 blocs, la dernière normalisation et la projection 2×2 concordent exactement avec `mtmd` pour les deux projecteurs. |
| IM-RoPE du décodeur | Coordonnées séparées validées contre ggml à deux largeurs de tête et parité exacte du chemin scalaire sur les positions texte testées. |
| Cache sparse multimodal | Sélections exactes sur deux grilles rectangulaires ; chaque clé de pool utilise les coordonnées de son premier membre. La régression texte de `blk.3` passe aux deux budgets. |
| Insertion image | Depuis les pixels, vecteurs projetés et indices PLE exacts, résidu `blk.3` et logits comparés au prompt mixte de référence ; même premier ID glouton sur les deux projecteurs. |
| Tokenizer Qwen4 | 4 570 identifiants exacts contre le tokenizer `llama.cpp` épinglé, avec aller-retour octet par octet pour le texte littéral. |
| OCR Q8_0 et BF16 | Les deux projecteurs transcrivent exactement les 108 caractères de trois images synthétiques ; le contrôle Q8_0 sous ASan/UBSan reproduit la sortie Release. |
| Experts IQ3_XXS sur Vega | `--hip` charge 980 Mio en VRAM. Le noyau reproduit bit à bit les 37 012 valeurs de référence ; les IDs gloutons et l’OCR concordent avec le moteur CPU. Voir [les mesures HIP, Vulkan et Strata](../tools/reference/VEGA.md). |
| Vision Q8_0 sur Vega | Les 27 blocs et la projection concordent avec `mtmd` sans erreur mesurable. La phase image complète est [1,54× plus rapide](../tools/reference/VEGA.md#standalone-vision-with-hip-projections) en médiane sur les trois images OCR ; 0 erreur sur 108 caractères, comme le BF16 sur CPU. |

## Contrôles pour `blk.3`

Le contrôle isolé alimente `blk.3` avec son entrée capturée dans
`llama.cpp`. Le contrôle enchaîné repart des identifiants du même prompt
et exerce les états successifs des quatre blocs.

- **Positions retenues :** avec le budget ISTA, le prompt court doit garder
  tout le préfixe causal. Avec un budget de test de 8, vérifier aussi les
  positions exclues au 12ᵉ token et le retour de la queue incomplète au
  token suivant. Comparer les ensembles, sans tenir compte de l’ordre du
  top-k.
- **Sortie d’attention :** comparer les projections de l’indexeur, la
  sortie avant la porte puis la projection finale. Donner à l’implémentation
  les mêmes entrées et le même ordre de tokens que la référence pour
  exercer les écritures successives dans le cache.
- **Bloc intégré :** comparer les experts sur l’entrée FFN capturée et
  rejouer les hyper-connexions avec les sorties capturées. Mesurer ensuite
  le résidu du bloc complet, d’abord sur le résidu amont capturé puis
  en repartant des identifiants du prompt.

## Contrôles pour le premier bloc vision

Alimenter le bloc avec `inp_pos_emb` capturé pour chaque projecteur.
Vérifier les quatre plans de positions `(y, x, y, x)` dans l’ordre
exact des patches, puis `ln1-0`, `Qcur_rope-0`, `Kcur_rope-0`,
`attn_out-0`, `ffn_out-0` et `layer_out-0` sur une grille carrée et une
grille rectangulaire. Enchaîner les blocs après ces contrôles isolés.

## Contrôles pour l’insertion image

Capturer d’abord une image rectangulaire entre un préfixe et un suffixe
texte, avec l’image entière dans le même lot de décodage de référence.
Pour une grille fusionnée de largeur `nx` et de hauteur `ny`, comparer
exactement les plans `[base, base + i/nx, base + i%nx, 0]` et la reprise
du texte à `base + max(nx, ny)`. Vérifier séparément l’ordre causal des
lignes de cache, la rotation de chaque clé agrégée à la position de son
premier membre, et les indices PLE calculés avec le token image `248056`.
Comparer ensuite les résidus et les logits du prompt mixte et rejouer
la régression texte seul avant de passer à l’OCR.

# Architecture et références

## Fichiers et placement mémoire

| Fichier | Contenu | Placement visé |
| --- | --- | --- |
| GGUF ISTA `IQ3_XXS`, shard 1 | Poids mixtes de Qwen4, dont embeddings BF16 et bloc MTP | `mmap` en lecture seule ; calcul et cache d’experts partagés entre DDR4 et VRAM |
| GGUF ISTA `Q8_0`, shard 2 | `per_layer_token_embd.weight`, 160 003 584 lignes de 128 valeurs | NVMe et cache de pages Linux ; lecture des lignes utiles |
| Projecteur `Q8_0` | Encodeur et projection d’images | Chargé pour les requêtes image ; placement CPU/GPU à mesurer |

Une ligne de la table n-gram contient quatre blocs `Q8_0` de 34 octets, soit 136 octets. L’inspecteur ne lit ni ne déquantifie les lignes : il vérifie les plages de données avant de les exposer sous forme de vues sur le fichier mappé.
La lecture des métadonnées et des descripteurs est bornée aux 16 premiers Mio de chaque fichier, assez pour les trois en-têtes vérifiés.

## Embeddings texte

L’embedding du token convertit une seule rangée de `token_embd.weight` de BF16 vers F32. La recherche n-gram utilise le token courant et les deux positions précédentes d’une séquence contiguë. Au début de la séquence ou après un token de fin, l’historique manquant est remplacé par l’identifiant de fin ; le token de fin lui-même garde son propre historique. Les multiplicateurs, les offsets et les tailles de tables viennent des métadonnées GGUF.

Les huit têtes bigrammes puis les huit têtes trigrammes donnent seize indices. Les plages de hachage finissent à la ligne 160 003 086 (borne exclue), laissant 498 lignes de remplissage dans ce GGUF. Seules les lignes demandées sont déquantifiées ; leur concaténation produit les 2 048 valeurs de l’embedding n-gram. Le Ryzen convertit les échelles FP16 des blocs avec F16C. Le test de référence compare séparément les indices, les valeurs déquantifiées et l’embedding BF16.

Sur les cinq tokens de la [référence CPU](../tools/reference/README.md), les 80 indices et les 20 480 valeurs d’embedding correspondent exactement à la trace de `llama.cpp` sur les poids ISTA.

## Chemin de calcul à reproduire

Le modèle texte enchaîne 30 couches Gated DeltaNet et 10 couches Qwen Sparse Attention, par groupes de trois couches linéaires suivies d’une couche sparse. Chaque couche dispose de 256 experts routés ; huit sont actifs par token, en plus de l’expert partagé. La table n-gram alimente la deuxième couche. Le shard principal contient un 41ᵉ bloc dédié à MTP ; la première référence utilise le décodage sans spéculation.

L’en-tête du shard ISTA indique des formats différents pour un même rôle
selon la couche : les projections DeltaNet mêlent Q4_K, Q5_K, Q6_K et
IQ4_XS, tandis que les experts routés mêlent IQ1_M, IQ2 et IQ3. Tous les
formats relevés dans le tronc disposent d’un produit scalaire dans le
build ggml CPU épinglé. Les dimensions et le format doivent donc être
vérifiés pour chaque tenseur chargé.

Le graphe de référence initialise quatre branches résiduelles à partir du même embedding de token. Dans chaque couche, il mélange les branches avant l’attention et avant le MoE, puis réinjecte la sortie dans les branches. Pour comparer une implémentation couche par couche, les sorties nommées `model.input_embed`, `hc_init` et `l_last` donnent des points de contrôle avant et après ces mélanges.

Sur la couche 0, le moteur applique RMSNorm séparément à chaque branche, puis les projections Q8_0 de rang 256 et les portes sigmoïdes. Le tenseur fusionné `down_inject` contient les 256 lignes de projection, puis les quatre coefficients de réinjection. Avec les kernels CPU de ggml, les entrées mélangées et les branches réinjectées correspondent exactement sur les cinq tokens de référence, en utilisant les sorties DeltaNet et MoE de `llama.cpp`.

Le chemin CPU de la couche 0 conserve trois pas de convolution et un état
DeltaNet par tête de valeur. Le MoE renormalise les poids des huit experts
retenus et ajoute la sortie de l’expert partagé, modulée par une porte
sigmoïde. Pour les produits matrice-vecteur, ce chemin utilise les kernels
CPU de ggml ([licence MIT](https://github.com/ggml-org/llama.cpp/blob/ad4b0a309/LICENSE))
sur les poids GGUF mappés. Le graphe du moteur ne dépend pas de `libllama`.
Le [contrôle de la couche 0 complète](../tools/reference/README.md) retrouve
les 40 identifiants d’expert dans le même ordre et les 40 960 valeurs de
sortie avec un écart absolu maximal de `4,77 × 10⁻⁷`.

Dans la deuxième couche (`blk.1`), le PLE est ajouté aux branches
résiduelles avant le mélange d’attention. Les projections BF16 de
l’embedding n-gram donnent une clé par branche et une valeur commune.
La porte de chaque branche utilise le produit scalaire entre sa clé et son
résidu normalisés. La convolution causale applique quatre coefficients aux
positions `t-9`, `t-6`, `t-3` et `t`, sur les valeurs modulées par leur porte
puis normalisées. Le chemin token par token garde les deux derniers identifiants
pour le hachage n-gram, ainsi que l’historique de convolution et les états
DeltaNet propres à la séquence.

Sur 15 tokens ISTA, les 120 identifiants d’expert concordent avec la
référence. L’écart absolu maximal en sortie des deux couches est de
`9,29 × 10⁻⁴` face au préremplissage en bloc et de `9,25 × 10⁻⁴` face à
la référence token par token avec repacking. Entre ses deux modes, `llama.cpp` présente
lui-même un écart maximal de `8,44 × 10⁻⁴` sur cette sortie.

`blk.2` réutilise le même chemin DeltaNet et MoE, avec son propre état
récurrent, des projections Q4_K et des experts IQ2_XXS/IQ2_XS. Le
[contrôle CPU](../tools/reference/README.md) compare séparément les
kernels avec et sans réorganisation des poids. Face à l’oracle série
sans repacking, les trois premiers blocs concordent bit à bit sur le
prompt de 15 tokens. Avec repacking, le rejeu de la projection Q4_K
seule diffère de `1,43 × 10⁻⁶` au maximum, et ce type d’écart peut
changer la quantification des activations des blocs suivants.

Les limites de la première comparaison sont les mêmes identifiants de tokens, les mêmes poids, une seule séquence et une trace des logits avant échantillonnage. La correction du chemin récurrent se mesure sur plusieurs pas, pas seulement sur le premier token. Les mesures sur la Vega séparent préremplissage et génération et distinguent les pages froides et déjà mises en cache.

## Référence pour la première attention sparse (`blk.3`)

Le GGUF ISTA marque `blk.3` comme non récurrent et lui donne un ratio de
compression de 4. Le [graphe Qwen4](https://github.com/ggml-org/llama.cpp/blob/ad4b0a3092d6ceec471ec6c973adbba817380351/src/models/qwen4exp.cpp#L891)
regroupe donc les clés brutes de l’indexeur par quatre positions
consécutives. Il moyenne ces clés, applique RMSNorm, puis RoPE à la position
du premier membre. Les quatre têtes de l’indexeur votent par la somme de
leurs produits scalaires rectifiés, pondérés par `1/√128`.

Le [cache hybride de référence](https://github.com/ggml-org/llama.cpp/blob/ad4b0a3092d6ceec471ec6c973adbba817380351/src/llama-memory-hybrid-idx.cpp#L937)
rend un bloc visible dès que son quatrième token est présent. Les trois
positions au plus du bloc incomplet sont toujours retenues. Le budget de
2 048 positions pleines correspond à 512 blocs ; le premier bloc peut être
écarté au 2 052ᵉ token. Pour un contrôle court, un budget de 8 dans la
référence de test permet d’exercer la même sélection dès le 12ᵉ token.
Comparer les positions retenues plutôt que l’ordre renvoyé par le top-k.

L’attention a 16 têtes de requête et 2 de clé/valeur, de dimension 256.
Chaque tête de requête a sa propre porte sigmoïde, appliquée avant la
projection de sortie. L’IM-RoPE tourne 64 dimensions avec une base de
10 000 000 et des sections `[11, 11, 10, 0]`. Pour du texte, les trois
coordonnées utilisées sont égales ; le quatrième plan n’est pas utilisé.
La rotation se réduit au couplage NeoX sur les 64 premières dimensions.
Une comparaison au kernel CPU de ggml sur
16 têtes et quatre positions (de 0 à 65 535) donne `1,19 × 10⁻⁷` d’écart
maximal. La configuration CPU de référence stocke les K/V et les clés
d’indexeur en FP16. En attention CPU sans Flash Attention, le produit
scalaire garde la requête en F32 : le kernel ggml `FP16 × F32` reproduit
exactement les scores du graphe sur un cas de test de 15 positions et
16 têtes.

Ce bloc garde deux hyper-connexions, avant l’attention et avant le MoE.
Dans le GGUF ISTA, ses trois projections d’experts routés sont `IQ2_S` ;
les trois projections de l’expert partagé sont `Q8_0`.

Sur 15 tokens ISTA, les positions de l’indexeur et les experts du MoE
concordent exactement sur les entrées capturées, au budget d’origine et
au budget de test de 8. Le contrôle strict du bloc est complété par
un contrôle enchaîné sur les traces avec et sans repacking.

## Disposition du tronc texte ISTA

Le shard principal annonce 41 blocs, dont un MTP. Le tronc a 30 blocs
DeltaNet et 10 blocs sparse (indices `3, 7, …, 39`, compression de 4).
La PLE n’intervient qu’avant l’attention du bloc 1. Les blocs gardent
chacun leur état récurrent ou leurs caches KV et d’indexeur.

| Tenseur | Formats rencontrés dans le tronc |
| --- | --- |
| DeltaNet QKV + porte | `Q4_K`, `Q5_K`, `IQ4_XS` |
| Sortie DeltaNet | `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_XS` |
| Requête sparse + porte | `Q4_K`, `Q5_K`, `IQ4_XS` |
| Sortie sparse | `Q4_K`, `Q5_K`, `Q6_K` |
| Expert routé, porte et montée | `IQ2_XXS`, `IQ2_XS`, `IQ3_XXS`, `IQ3_S`, `IQ2_S`, `IQ1_M` |
| Expert routé, descente | `IQ2_XXS`, `IQ2_XS`, `IQ3_XXS`, `IQ3_S`, `IQ2_S` |

La tête de sortie applique le dernier mélange hyper-connexion BF16
sans réinjection, puis projette sur 248 320 logits en Q6_K. Sur le
résidu capturé, les logits sont identiques bit à bit. Sur le prompt
court, le modèle complet reproduit les 32 identifiants gloutons de
la référence avec et sans repacking.

Avec `--hip`, le moteur charge en VRAM les dix tenseurs routés `IQ3_XXS`
et la projection `output.weight` en `Q6_K`, dans leur disposition GGUF.
Le CPU quantifie chaque activation en `Q8_K` comme la référence épinglée.
Les noyaux Vega reproduisent les huit accumulateurs FMA et la réduction
AVX2 du Ryzen. Le mélange final BF16, le routeur et les autres
projections du tronc texte restent sur CPU.

## Entrée image

Les deux projecteurs ont la même architecture `qwen3vl_merger` :
27 blocs vision de largeur 1 152, 16 têtes, patches de 16×16, fusion
spatiale 2×2 et sortie de largeur 2 048. Les images RGB sont
redimensionnées sur une grille de multiples de 32, par bicubique
avec antirepliement, puis normalisées avec la moyenne et l’écart type
du GGUF (`0,5` sur chaque canal dans les deux fichiers).

Pour une image fixe, les deux convolutions de patch reçoivent la même
image. Sur CPU, `ggml_conv_2d` utilise des opérandes FP16 et accumule en
F32. Les deux sorties sont additionnées avant le biais. Chaque groupe
2×2 est rangé haut gauche, haut droite, bas gauche, bas droite. La
grille apprise 48×48 est interpolée en bilinéaire avec coins alignés,
puis rangée dans le même ordre avant son addition aux patches.

Chaque bloc applique une LayerNorm avant l’attention bidirectionnelle
et avant le FFN GELU. L’attention pose le RoPE vision sur Q et K
avec 16 têtes de largeur 72 et des coordonnées `(y, x, y, x)` dans
l’ordre des patches. Les deux sous-couches réinjectent leur sortie
dans le résidu. Le contrôle CPU utilise le chemin sans flash attention.

Après les 27 blocs, une dernière LayerNorm agit sur chaque patch.
La projection regroupe les quatre patches de chaque cellule 2×2
en un vecteur de largeur 4 608 et applique `mm.0`, GELU, puis `mm.2`.
Elle livre un vecteur de largeur 2 048 par cellule pour le tronc texte.

Avec `--hip`, les projections QKV, sortie d’attention et montée FFN
des 27 blocs, ainsi que `mm.0` et `mm.2`, utilisent la Vega lorsque leurs
poids sont en Q8_0. Chaque nœud quantifie ses activations sur CPU en Q8_0,
calcule sur les poids GGUF résidents, puis rend le résultat F32 au graphe
CPU avant le biais. Les 312 Mio de poids sont libérés avant le chargement
des experts texte. Le projecteur BF16 s’exécute sur CPU.

Chaque vecteur remplace l’embedding de texte dans les quatre branches
résiduelles. Les cellules image passent dans l’ordre des lignes, avec
`248056` comme identifiant pour le PLE. Pour une grille fusionnée `nx×ny`,
la cellule `i` reçoit les coordonnées `[base, base+i/nx, base+i%nx, 0]`
et le texte reprend à `base+max(nx,ny)`. Les caches et les pools sparse
suivent l’ordre des cellules même si plusieurs cellules partagent la
même position temporelle.

Le [projecteur BF16 ISTA][vision-bf16] est la référence OCR ;
son SHA‑256 est `93d26db1c905ea7fe0635cd85ff7622c477b94dc5d6fbe3f9926a14ad123d69a`.
Le projecteur Q8_0 garde les poids des patches et les biais en F32,
les projections de descente FFN en FP16 et les autres grandes
projections en Q8_0.

## Sources

- [Format GGUF v3](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md) et [identifiants de types ggml](https://github.com/ggml-org/llama.cpp/blob/ad4b0a3092d6ceec471ec6c973adbba817380351/ggml/include/ggml.h).
- [Fiche du modèle Qwen](https://huggingface.co/Qwen/Qwen4-35B-A3B) et [publication des poids quantifiés ISTA](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF).
- [Implémentation de référence Qwen4 dans llama.cpp](https://github.com/ggml-org/llama.cpp/blob/ad4b0a3092d6ceec471ec6c973adbba817380351/src/models/qwen4exp.cpp), figée au commit du checkout Debian.
- [Accès mémoire GCN](https://gpuopen.com/learn/gcn-memory-coalescing/) et [guide de performance HIP](https://rocm.docs.amd.com/projects/HIP/en/latest/how-to/performance_guidelines.html).

[vision-bf16]: https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/blob/6a7eea27f3085e7e74834fc20e4267ef8665f4db/mmproj-Qwen4-35B-A3B-BF16.gguf

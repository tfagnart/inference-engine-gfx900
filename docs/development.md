# Développement par fonctionnalité

Chaque jalon livre un chemin exécutable et un contrôle reproductible sur les
poids ISTA. Le [graphe CPU `llama.cpp` épinglé](../tools/reference/README.md)
fait foi pour les valeurs intermédiaires ; le moteur réutilise les kernels
nécessaires et garde son propre chemin d’exécution.

1. **Cadrer.** Fixer l’entrée, les sorties et l’état à vérifier. Relever les
   types et dimensions dans les GGUF réels, et documenter les sources
   upstream et leurs licences dans [l’architecture](architecture.md).
2. **Déléguer.** Confier aux agents Strata locaux la lecture upstream,
   l’implémentation et les contrôles par lots indépendants, avec des fichiers
   attribués et un contrat de trace commun. Laisser Strata tourner pendant
   ce travail.
3. **Vérifier sur Debian.** Après la fin des agents, compiler et relire les
   patches. Pour les essais gourmands en RAM ou en VRAM, arrêter Strata le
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
| Première attention Qwen Sparse (`blk.3`) | Indexeur et attention isolés validés au budget ISTA et au budget réduit ; bloc complet et enchaînement à vérifier. |
| Tronc texte complet | Logits du premier token, puis plusieurs pas de génération gloutonne. |
| Entrée image | Vérifier le projecteur Q8_0 face au BF16 sur des cas OCR. |
| Exécution Vega | Comparer HIP, Vulkan et Strata : préremplissage, génération et image séparés, à froid et à chaud. |

## Contrôles pour `blk.3`

Le générateur de trace et l’indexeur peuvent avancer pendant le diagnostic de
`blk.2` : le contrôle isolé alimente `blk.3` avec son entrée capturée dans
`llama.cpp`. Le contrôle du tronc enchaîné reste un jalon distinct.

- **Positions retenues :** avec le budget ISTA, le prompt court doit garder
  tout le préfixe causal. Avec un budget de test de 8, vérifier aussi les
  positions exclues au 12ᵉ token et le retour de la queue incomplète au
  token suivant. Comparer les ensembles, sans tenir compte de l’ordre du
  top-k.
- **Sortie d’attention :** comparer les projections de l’indexeur, la
  sortie avant la porte puis la projection finale. Donner à l’implémentation
  les mêmes entrées et le même ordre de tokens que la référence pour
  exercer les écritures successives dans le cache.
- **Bloc intégré :** comparer les experts et le résidu après l’attention et
  le MoE. Isoler cet écart des effets transmis par les trois couches
  précédentes.

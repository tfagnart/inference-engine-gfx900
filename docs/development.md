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
| Troisième couche DeltaNet (`blk.2`) | Composants isolés et sortie des trois couches sur le même prompt, face aux traces batch et série. |
| Première attention Qwen Sparse (`blk.3`) | RoPE, cache KV et indexeur ; contrôler les positions sélectionnées et la sortie avant/après le seuil du top-k. |
| Tronc texte complet | Logits du premier token, puis plusieurs pas de génération gloutonne. |
| Entrée image | Vérifier le projecteur Q8_0 face au BF16 sur des cas OCR. |
| Exécution Vega | Comparer HIP, Vulkan et Strata : préremplissage, génération et image séparés, à froid et à chaud. |

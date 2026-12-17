# Chatbot Service Client basé sur les LLM

## Contexte du projet

Une entreprise spécialisée dans le commerce en ligne souhaite automatiser son service client afin de répondre aux demandes des utilisateurs concernant les **commandes**, les **paiements**, les **remboursements**, les **livraisons** et la **gestion des comptes**.

Vous êtes chargés de développer un chatbot intelligent basé sur les **Large Language Models (LLM)**, capable de comprendre les demandes des utilisateurs et de générer des réponses pertinentes.

Le projet consiste à préparer un dataset conversationnel, comprendre les architectures Transformers et adapter un modèle pré-entraîné avec **LoRA**. Vous expérimenterez ensuite **QLoRA** pour optimiser la consommation mémoire, avant d'évaluer les résultats et d'utiliser **vLLM** pour optimiser l'inférence.

## Source des données & Modèle

| Élément | Valeur |
|---|---|
| **Dataset** | Bitext Customer Support LLM Chatbot Training Dataset |
| **Modèle** | Qwen2.5-1.5B-Instruct |

## Objectifs du projet

Développer un chatbot spécialisé dans le service client en adaptant un LLM pré-entraîné.

Le projet doit permettre de :

- Préparer un dataset conversationnel avec les techniques de preprocessing NLP.
- Comprendre les architectures Transformers et les mécanismes des LLM.
- Réaliser un Fine-Tuning avec LoRA sur 10 epochs.
- Expérimenter QLoRA et la quantification 4-bit.
- Comparer les performances des modèles initial, LoRA et QLoRA.
- Évaluer la qualité des réponses avec des métriques automatiques et humaines.
- Optimiser l'inférence avec vLLM.

## Travail à réaliser

### Étape 1 — Exploration des données et preprocessing NLP

- [ ] Charger et explorer le dataset avec Hugging Face Datasets.
- [ ] Analyser les catégories, les intentions et les paires instruction/réponse.
- [ ] Identifier les doublons, les valeurs manquantes et les incohérences.
- [ ] **Text Cleaning** : normalisation des espaces, nettoyage des caractères spéciaux et des textes.
- [ ] Analyse du tokenizer du modèle Qwen2.5-1.5B-Instruct.
- [ ] Tokenization et analyse du nombre de tokens par conversation.
- [ ] Préparation des conversations au format **System**, **User** et **Assistant**.
- [ ] Application du Chat Template avec `apply_chat_template()`.
- [ ] Création des ensembles **Train / Validation / Test (80/10/10)**.

### Étape 2 — Transformers et préparation du LLM

- [ ] Comprendre l'architecture Transformer et le mécanisme Self-Attention.
- [ ] Étudier Query, Key, Value, Multi-Head Attention et Positional Encoding.
- [ ] Comprendre les architectures Encoder-only, Decoder-only et Encoder-Decoder.
- [ ] Comprendre le pré-entraînement, l'Instruction Tuning et le Fine-Tuning.
- [ ] Charger Qwen2.5-1.5B-Instruct avec Transformers.
- [ ] Analyser les caractéristiques du modèle : nombre de paramètres, couches et dimensions.

### Étape 3 — Fine-Tuning avec LoRA

- [ ] Étudier le fonctionnement de **Parameter-Efficient Fine-Tuning (PEFT)**.
- [ ] Configurer les hyperparamètres LoRA : `r`, `lora_alpha`, `lora_dropout` et `target_modules`.
- [ ] Identifier les couches d'attention à adapter (`q_proj`, `k_proj`, `v_proj`, `o_proj`).
- [ ] Configurer les adaptateurs avec Hugging Face PEFT.
- [ ] Utiliser TRL et `SFTTrainer` pour le Supervised Fine-Tuning.
- [ ] Implémenter **Early Stopping** pour arrêter l'entraînement en cas d'absence d'amélioration de la Validation Loss.
- [ ] Configurer les hyperparamètres et entraîner le modèle sur **10 epochs**.
- [ ] Suivre les Training Loss et Validation Loss.
- [ ] Sauvegarder les adaptateurs et tester le modèle entraîné.

### Étape 4 — Optimisation avec QLoRA et évaluation des modèles

- [ ] Comprendre la quantification et les précisions **FP16**, **BF16** et **INT4**.
- [ ] Étudier QLoRA, **NF4** et **Double Quantization**.
- [ ] Charger le modèle en 4-bit avec BitsAndBytes et appliquer LoRA.
- [ ] Implémenter Early Stopping.
- [ ] Entraîner le modèle sur **10 epochs** et analyser la consommation mémoire.

#### Évaluation comparative

- [ ] Comparer le modèle initial, LoRA et QLoRA.
- [ ] Utiliser les métriques **BLEU**, **ROUGE** et **BERTScore**.
- [ ] Analyser les Training Loss, Validation Loss et temps d'entraînement.
- [ ] Réaliser une évaluation humaine : pertinence, exactitude, cohérence et qualité des réponses.
- [ ] Identifier les hallucinations et justifier le choix du modèle final.

### Étape 5 — Optimisation avec vLLM

- [ ] **Utilisation de vLLM** : déployer le modèle final avec vLLM et configurer son API.

## Modalités pédagogiques

- **Travail** : individuel
- **Temporalité** : 5 jours
- **Période** : du 07/12/2026 au 11/12/2026, avant minuit

## Modalités d'évaluation

| Épreuve | Durée | Contenu |
|---|---|---|
| **Démonstration technique** | 10 min | Présentation de la solution développée, de l'architecture Transformer, de la préparation du LLM et des deux approches de Fine-Tuning (LoRA et QLoRA), ainsi que des résultats obtenus. |
| **Code Review et culture projet** | 10 min | Examen de l'organisation du code, de la qualité des développements, de la structuration du projet et de l'implémentation de l'optimisation de l'inférence avec vLLM. |
| **Mise en situation technique** | 10 min | Réalisation d'une modification, d'un test ou d'une amélioration d'une fonctionnalité existante, avec explication et justification des choix techniques. |

## Critères de performance

1. Préparation et analyse des données
2. Compréhension de l'architecture Transformer et du LLM
3. Implémentation du Fine-Tuning avec LoRA & QLoRA
4. Évaluation et comparaison des modèles
5. Optimisation de l'inférence avec vLLM
6. Qualité du code et maîtrise technique

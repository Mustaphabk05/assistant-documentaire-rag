# Assistant documentaire RAG

Un assistant qui répond à des questions en français à partir de documents PDF, en citant la page d'où vient chaque information. S'il ne trouve pas la réponse dans les documents, il le dit au lieu d'inventer.

![Page d'accueil](captures/accueil.png)

## Exemples

**Une question dont la réponse est dans les documents.** La réponse cite ses sources, et l'interface affiche les passages utilisés avec leur score.

![Réponse avec sources](captures/reponse.png)

Chaque passage affiché se déplie pour montrer le texte d'origine, avec deux scores : la similarité de sens et le bonus des mots-clés.

![Passages utilisés](captures/sources.png)

**Une question dont la réponse n'est pas dans les documents.** Le cours cite la loi de Pareto dans une liste, sans l'expliquer : l'assistant répond qu'il ne sait pas.

![Refus d'inventer](captures/refus.png)

## Comment ça marche

Le projet suit le principe du RAG (*Retrieval-Augmented Generation*) : avant de répondre, on va chercher dans les documents les passages utiles, et on demande au modèle de langage de répondre uniquement à partir d'eux.

```
Indexation (une seule fois)
  PDF  ->  découpage en morceaux de 800 caractères  ->  embeddings (Gemini)  ->  index.json

À chaque question
  question  ->  embedding  ->  recherche hybride dans l'index  ->  6 meilleurs passages
            ->  LLM (GPT-OSS 120B via Groq)  ->  réponse + sources
```

## Choix techniques

- **Recherche hybride.** Le score d'un passage combine la similarité cosinus entre les embeddings (le sens) et un bonus quand les mots-clés de la question apparaissent dans le passage. La recherche par sens seule ratait parfois les termes précis, comme les noms propres ou les sigles.
- **Similarité cosinus écrite à la main**, sans base vectorielle externe. Les vecteurs sont stockés dans un simple fichier JSON. Pour quelques centaines de passages, c'est largement suffisant ; pour un vrai volume, il faudrait passer à une base comme Chroma ou pgvector.
- **Consigne stricte au modèle** : répondre seulement à partir des extraits, citer `(fichier, p. X)` et dire « je ne sais pas » si l'information manque.
- **Embeddings en ligne** (Gemini) plutôt qu'en local, pour garder une installation légère sans PyTorch.

## Limites connues

- Le texte contenu dans des **images** (schémas, diapositives scannées) n'est pas lu. Une étape d'OCR serait nécessaire.
- En reformulant, le modèle peut légèrement déformer une information. Les passages d'origine sont affichés pour pouvoir vérifier.
- La version gratuite de l'API Gemini limite le nombre d'embeddings par minute : l'indexation se fait par lots, avec une pause entre deux lots.

## Technologies

Python, LangChain, Flask, Google Gemini (embeddings), Groq (LLM), pypdf.

## Installation

Prérequis : Python 3.10 ou plus récent, une clé API Groq ([console.groq.com](https://console.groq.com)) et une clé API Gemini ([aistudio.google.com](https://aistudio.google.com)), toutes deux gratuites.

```bash
git clone https://github.com/Mustaphabk05/assistant-documentaire-rag.git
cd assistant-documentaire-rag
python -m venv venv
venv\Scripts\activate          # sous Linux / macOS : source venv/bin/activate
python -m pip install -r requirements.txt
```

Copier `.env.example` en `.env` et y mettre ses clés :

```
GROQ_API_KEY=...
GOOGLE_API_KEY=...
```

Créer un dossier `docs/` et y placer les PDF à interroger (avec du texte sélectionnable, pas des scans).

## Utilisation

Interface web :

```bash
python app.py
```

puis ouvrir http://127.0.0.1:5000.

Version en ligne de commande :

```bash
python rag.py
```

Au premier lancement, l'index est construit et enregistré dans `index.json`. Pour changer de documents, supprimer ce fichier.

## Auteur

Mustapha Ben Khelifa, étudiant en 3e année de Licence en Informatique de Gestion, parcours Business Intelligence, IHEC Carthage.
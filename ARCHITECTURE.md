# Architecture de reference

## Local implementation

```mermaid
flowchart TD
    Intake[JSON claim and attachments] --> Validate[Validate and classify]
    Validate --> Vision[Vision agent]
    Validate --> Docs[Text, PDF and OCR agent]
    Validate --> Contract[Policy catalog and clause retrieval]
    Vision --> Facts[Structured evidence]
    Docs --> Facts
    Contract --> Facts
    Facts --> Audit[Evidence consistency and fraud scoring]
    Audit --> Store[Validated EvidenceStore]
    Store --> Arbiter[Blind decision arbiter]
    Arbiter --> Check[Validate evidence IDs, clauses and compensation]
    Check --> Letter[Decision and draft letter]
    Check --> Review[Human review queue]
```

Only the intake and specialist stages receive raw attachments. The arbiter takes the EvidenceStore as its only argument. The coordinator validates the exact retrieved text before arbitration and rejects invalid decisions after arbitration. When a specialist fails, its state becomes an evidence record and the remaining specialists run. Reviewers can record a status and note in the Streamlit session without changing the original decision or its citations.

```text
Dossier entrant
    |
    v
Validation -> Classification -> Orchestrateur deterministe
                                |        |        |
                                v        v        v
                         Image agent  PDF agent  Form/audio agent
                                \        |        /
                                 v       v       v
                              EvidenceStore
                                  |
                 +----------------+----------------+
                 v                                 v
          Raisonneur contrat                 Agregateur fraude
                 |                                 |
                 +----------------+----------------+
                                  v
                         Auditeur de coherence
                                  |
                         Arbitre aveugle
                                  |
                    Decision ou revue humaine
                                  |
                         Lettre de sortie
```

## Regle d'architecture

Le coordinateur est du code. Il determine les etapes, les retries et les etats d'erreur. Un modele de langage ne doit pas decider dynamiquement quelles etapes de controle sont necessaires.

## Frontiere EvidenceStore

Les specialistes lisent les pieces qui correspondent a leur role et ecrivent des preuves structurees. L'arbitre recoit uniquement le contenu valide de l'EvidenceStore. Le test minimal consiste a executer l'arbitre avec les pieces brutes indisponibles.

## Etats d'erreur minimaux

- `invalid_input` : dossier incomplet ou type de fichier non supporte ;
- `low_quality` : image, audio ou document inutilisable ;
- `extraction_failed` : extraction partielle ou en echec ;
- `citation_invalid` : preuve citee absente de l'EvidenceStore ;
- `needs_human_review` : ambiguite, risque eleve ou confiance insuffisante.

## Technologies possibles

Python, Pydantic, FastAPI, pytest, Next.js et TypeScript sont recommandes mais non obligatoires. LiteLLM, Transformers, Supabase et Langfuse sont des options. Une solution sans cloud est recevable si elle est reproductible.

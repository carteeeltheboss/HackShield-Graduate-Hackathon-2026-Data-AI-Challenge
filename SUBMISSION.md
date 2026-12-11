# Checklist de rendu

## A remettre

- [x] Installation et lancement depuis un clone propre. [Instructions](README.md#run-vericlaim-locally) · [Verification](results/SUBMISSION_COMPLIANCE.md#clean-clone-and-publication)
- [x] Prototype execute sur les quatre dossiers officiels et le dossier de demonstration. [Cas officiels et mesures](results/SUBMISSION_COMPLIANCE.md#mandatory-evaluation)
- [x] Contrat de l'EvidenceStore et schema de decision. [EvidenceStore](contracts/evidence-store.schema.json) · [Decision](contracts/decision.schema.json)
- [x] Decision avec preuves verifiables et franchise de 300 EUR. [Decision JSON](results/example-decision.json) · [Validateur](vericlaim/evidence.py)
- [x] Score de risque et signaux explicables. [Fraude](vericlaim/pipeline.py#L119) · [Resultats par dossier](results/submission-metrics.json)
- [x] Revue humaine et erreurs de lecture, de schema ou de citation. [Orchestrateur](vericlaim/pipeline.py) · [Tests](tests/test_vericlaim.py)
- [x] Protocole, evaluation officielle et scenarios independants. [Metriques obligatoires](results/SUBMISSION_COMPLIANCE.md#mandatory-evaluation) · [Evaluation finale](results/FINAL_DELIVERY.md)
- [x] Limites, cout, latence et risques. [Mesures, hypothèses et limites](results/SUBMISSION_COMPLIANCE.md)
- [x] Presentation de sept minutes. [PDF](latex/presentation.pdf) · [Deroule](latex/RUN_OF_SHOW.md)
- [x] Aucun secret, dossier client ni jeu de donnees brut interdit detecte dans le perimetre inspecte. [Audit et perimetre](results/SUBMISSION_COMPLIANCE.md#repository-history)

## Equipe et branche

**VeriClaim · HANFAOUI Karim et KAFIF Imane**

- [Branche publique `team-vericlaim`](https://github.com/carteeeltheboss/HackShield-Graduate-Hackathon-2026-Data-AI-Challenge/tree/team-vericlaim)
- [Poids et sommes de controle](https://huggingface.co/carteeeltheboss/HackShield-Graduate-Hackathon-2026-Data-AI-Challenge)
- [Comparaison avec le `main` central pour une PR inter-forks](https://github.com/BendaoudHamza/HackShield-Graduate-Hackathon-2026-Data-AI-Challenge/compare/main...carteeeltheboss:team-vericlaim?expand=1)
- [Droits d'acces, licences et points ouverts](results/SUBMISSION_COMPLIANCE.md#clean-clone-and-publication)

**Titre de PR proposé** `VeriClaim — soumission de l’équipe HANFAOUI Karim / KAFIF Imane`

**Résumé de PR proposé** Prototype de tri de sinistres avec analyse photo, OCR, clauses contractuelles, score de risque, preuves citables et revue humaine. Les quatre cas du kit sont reproduits et 11 scénarios indépendants complètent l’évaluation. Le présent fichier regroupe le lancement, les résultats, le coût et les liens vers le modèle et la présentation.

Après attribution du rôle `Write`, la branche peut être publiée directement sur le dépôt central. Si l’organisateur attribue un numéro `team-NN`, utiliser ce nom comme branche de destination.

```powershell
git push https://github.com/BendaoudHamza/HackShield-Graduate-Hackathon-2026-Data-AI-Challenge.git team-vericlaim:team-vericlaim
```

## Format de demonstration

1. Presenter le dossier entrant.
2. Montrer les sorties des specialistes.
3. Montrer l'EvidenceStore et les identifiants de preuves.
4. Afficher la decision, les citations et le score de fraude.
5. Executer un cas degrade et expliquer le comportement attendu.

## Questions de soutenance

- Quelle partie est deterministe et quelle partie est probabiliste ?
- Comment empechez-vous l'arbitre d'utiliser une piece brute ?
- Comment detectez-vous une citation inventee ?
- Quels cas doivent obligatoirement etre transmis a un humain ?
- Qu'avez-vous mesure, et quelles erreurs restent non mesurees ?

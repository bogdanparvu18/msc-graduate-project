# V14 — acceptarea contractelor de către motor

V14 leagă explicit contractele declarative de motorul care le execută. Importul verifică și compilează toate declarațiile executabile ale stratului de recunoaștere, produce un audit de acceptare, iar pornirea execuției verifică și interfața implementată de validator. O declarație executabilă necunoscută, neconsumată sau incompatibilă în acest strat blochează procesarea.

Validarea de producție aparține notebook-ului `notebooks/phase3/phase3_02_grounded_question_generation.ipynb`. Nu este necesar un motor Python paralel în afara notebook-ului. Notebook-ul de teste execută componentele reale cu intrări controlate.

## Versiunile acceptate

Release-ul se află în `outputs/phase3/sector2/contracts/v14/` și conține cele șapte perechi semantics/grammar plus gramatica engleză comună.

| Element | Versiune |
| --- | --- |
| Fișiere de gramatică | `*.grammar.v14.json` |
| Fișiere semantice | `*.semantics.v14.json` |
| Schema principală a gramaticii | `mmvqa-task-grammar-v14` |
| Schema principală semantică | `mmvqa-task-semantics-v14` |
| Schema internă de recunoaștere | `mmvqa-question-recognition-v1` |
| Politica de recunoaștere | `mmvqa-recognition-policy-v2` |
| Interfața validatorului | `mmvqa-v14-recognition-runtime-v2` |
| Schema gramaticii comune | `mmvqa-common-english-v1` |
| Manifestul release-ului | `contracts.v14.manifest.json`, `contracts_version: "v14"` |

Dacă repository-ul nu publică un manifest separat, motorul construiește manifestul SHA-256 din cele 15 fișiere verificate față de obiectele Git ale commitului selectat. Auditul se generează la import, nu se completează manual în JSON-urile taskurilor.

Producțiile gramaticale își păstrează schema. Politica de recunoaștere v2 cere păstrarea textului original și respinge vechea opțiune de rescriere automată. Motorul verifică explicit schemele principale și asocierea dintre fișiere. Documentele V14 nu sunt acceptate drept documente V13; nu există o retrogradare automată.

## Cele două etape de acceptare

1. **La import:** motorul verifică octeții și identitățile fișierelor, compatibilitatea schemelor și declarațiilor, apoi compilează registrul de recunoaștere. Auditul rezultă din această execuție Python.
2. **Înainte de execuție:** `_activate_recognition(registry, require_runtime=True)` verifică legarea release-ului acceptat și compatibilitatea interfeței implementate de validator. Censusul, procesarea cazurilor și apelurile de generare pornesc numai după această verificare.

Acceptarea contractului certifică suportul și compilarea regulilor. Pentru fiecare caz, dovezile S1/S8, răspunsul fixat și întrebarea generată trec în continuare prin verificările lor. Auditul de import nu acordă un verdict `accepted` unei întrebări și nu aprobă concepte clinice suplimentare.

## Ce trebuie să dovedească auditul

Fiecare regulă declarată în acest strat are o legătură verificabilă către fișierul sursă, poziția JSON, digestul declarației și digestul reprezentării compilate. Auditul acoperă:

- producțiile CFG și copiii lor;
- referințele, proprietarii regulilor și exporturile de roluri;
- adnotările pentru cap nominal, subiect și verb;
- interpretările intrărilor și politicile de verdict;
- regulile negative și diagnosticele comune;
- configurarea cititoarelor de dependențe;
- declarațiile de număr gramatical și regulile derivate.

Compilatorul reconciliază identitățile declarate cu identitățile efectiv compilate. Egalitatea numerelor de reguli nu este suficientă: o regulă lipsă nu poate fi compensată printr-o regulă duplicată sau inventată. Referințele nerezolvate, ciclurile, rolurile incompatibile și câmpurile executabile nesuportate împiedică acceptarea întregului release.

Release-ul inițial V14 păstrează cele 225 de producții declarate în PR32 și cele patru contraste negative derivate pentru comparațiile de cadre. Numerele afișate sunt calculate din documentele importate; aceste valori nu sunt o condiție numerică permanentă impusă altor release-uri.

Auditul certifică acoperirea declarațiilor de recunoaștere de către compilator. Descrierile în proză din contracte și îndeplinirea verificărilor semantice pentru un caz nu sunt certificate prin acest audit. Acoperirea empirică — ce reguli au fost exercitate de întrebările unui corpus — este o măsurătoare separată.

## Persistență și trasabilitate

Auditul este generat de motor și serializat canonic. SHA-256 al auditului este legat de release-ul verificat și de implementarea care l-a acceptat.

Auditul de import este păstrat separat de directorul strict al contractelor publicate. Registrul expune `acceptance_audit`, `acceptance_audit_sha256` și `acceptance_audit_path`. La pornirea unei rulări, motorul:

1. reverifică acceptarea și digestul;
2. include `acceptance_audit_sha256` și confirmarea interfeței efectiv implementate, `recognition_runtime_acceptance`, în build;
3. scrie atomic aceiași octeți canonici în `run/contract_acceptance.audit.json`;
4. înregistrează digestul și calea în informațiile rulării;
5. începe procesarea cazurilor după salvarea reușită.

Activarea recitește fișierele locale verificate și recompilă declarațiile, apoi compară rezultatul cu auditul propus. Această verificare este o etapă separată de transferul inițial: fiecare import verifică hashurile la admitere și încă o dată la activare, fără o nouă descărcare sau aprobare S1. Ea detectează inclusiv înlocuirea simultană a unui audit, a digestului lui și a nucleului de audit din registru.

Eșecul salvării blochează rularea. Finalizarea verifică existența auditului rulării și legarea sa la build; o copie modificată sau lipsă nu poate susține finalizarea.

## Migrarea inventarului și păstrarea comportamentului QA

Politica v2 păstrează operațiile și răspunsurile fixate. Un termen autorizat din `FINDING` sau `FINDING_TERM` poate apărea fără determinant. Absența acestuia nu declanșează `review`, `rejected` sau inserarea lui „the”. Articolele prezente, acordul cu subiectul, numărul cadrelor și referințele ambigue se verifică în continuare. La asamblare, textul și digestul întrebării trebuie să coincidă cu originalul primit de la model.

Proiecția pentru census exclude stratul de recunoaștere și auditul său, dar păstrează versiunile principale și numele perechilor V14. Migrarea V13 → V14 produce o identitate nouă a inventarului. Schimbarea politicii de recunoaștere în cadrul V14 modifică build-ul de generare și păstrează proiecția contractelor pentru census. Nu se normalizează documentele V14 la V13 pentru a reutiliza implicit un inventar vechi.

Replay-ul unui build istoric folosește commitul codului și commitul contractelor cu care a fost creat. Păstrarea acelor revizii permite reproducerea comportamentului V13. Motorul V14 cere release-ul său complet, inclusiv gramatica comună, identitatea recunoașterii și digestul auditului de acceptare.

## Verificări de regresie necesare

- Schemele vechi, perechile mixte și declarațiile de compatibilitate contradictorii sunt refuzate.
- Regulile sau cititoarele necunoscute și declarațiile executabile neconsumate blochează importul.
- Lipsa unei intrări din audit, o intrare suplimentară sau modificarea unei legări sursă/compilat sunt detectate.
- Modificarea auditului, absența lui sau eșecul persistării blochează acțiunea corespunzătoare.
- Interfața efectivă a validatorului trebuie să corespundă release-ului acceptat înainte de census sau generare.
- Întrebările acceptate păstrează formularea originală. Politica v2 nu extinde vocabularul autorizat.
- Identitatea censusului nu depinde de digestul auditului, iar build-ul de generare îl păstrează.

Testele completează verificarea de producție. Raportul vizibil din notebook-ul principal trebuie să arate ce release a fost acceptat, ce reguli au fost compilate și unde poate fi verificat auditul exact al rulării.

## Rezultatele migrării inițiale V13 → V14 cu politica v1

Rezultatele din această secțiune se referă la commitul `9ffdfce5`, anterior eliminării rescrierii automate. Verificarea din 9 decembrie 2026 a folosit notebookurile efective și contractele locale V14. Baza comparației este commitul PR32 `abf8779f3063d0b5b61245fac356db37143fd92c`. Resursele lingvistice au rămas la versiunile fixate de proiect; transporturile de rețea și LLM au fost blocate în teste.

| Verificare | Rezultat |
| --- | ---: |
| Verificări în suitele notebookului offline | 350/350 |
| Din acestea: noua suită de acceptare V14 | 73/73 |
| Din acestea: verificările manifestului | 49/49 |
| Exemple de formulare din contracte | 54/54 |
| Aserțiuni obligatorii asupra verificărilor exemplelor | 14/14 |
| Probe independente de admitere și integritate | 92/92 |
| Întrebări comparate PR32 → V14 | 233/233 cu rezultate identice |
| Teste omise | 0 |

Comparația celor 233 întrebări verifică verdictul, motivele și rezultatele verificărilor individuale: 53 rămân `accepted`, 137 rămân `rejected`, iar 43 rămân `review`. Răspunsurile fixe, planurile și cererile publice ale celor opt profiluri sintetice sunt păstrate. Aceasta este o verificare de regresie pe cazurile testate, nu o rulare a întregului corpus sau o evaluare a unui LLM.

Auditul generat pentru aceste contracte enumeră 331 declarații executabile acceptate, dintre care 225 producții, și patru reguli derivate suplimentare. Nu există declarații neconsumate sau nesuportate. Confirmarea runtime leagă șapte cititoare de dependențe și nouă funcții consumatoare de interfața `mmvqa-v14-recognition-runtime-v1`.

Revizia a detectat și a corectat suprascrierea posibilă a unei reguli derivate atunci când aceeași producție declara două câmpuri `reject_instead`. V14 permite explicit cel mult un asemenea contrast per producție și include un test de regresie pentru acest caz. Niciuna dintre producțiile existente nu avea nevoie de două contraste.

Rezultatele vechi salvate în notebookuri au fost șterse pentru a nu prezenta rulările V13 drept dovezi V14. O rulare nouă generează propriul audit, legat de commitul și fișierele efectiv importate.

# Manifest 3 - fork-only inventory

Klassificering av alla filer porten lagger till mellan uppstromstaggningen och vara
trader. Manifest 1 (`image-integration-points.md`) tackar seams i uppstroms agda
filer, manifest 2 (`fork-legs-in-upstream-files.md`) tackar vara leg i sadana. Den
har filen tackar det som ar **helt var**: filer som finns i R och inte i T.

Formalen ar ett avtal, inte en kopia-lista. En rad med `category: ours-only`
hoppades over villkorslost av grinden (matt: 2 rader -> `ours-only ok=0 missing=0
skipped=2`, exit 0), sa ett groent manifest 3 kontrollierte bara radstrukturen.
Grinden i Task 3B kontrollerar nu raden mot **ref:er**: existens i R, franvaro i T,
och varje ankare pathavgransat i R. Den kontrollerar aven att inventariet ar
slutet: varje tillagd fil ar rad, undantag eller ankare-undantag - inget dar.

## Urval

Refs (matta, kopierade exakt):

  T = windows-2026.12.29 = 41feea0418d67dd6e6e9ae6c910bc43ec78fa2e3 (taggobjektet 8bd78a18de034fe0cc268360fb4c5d9a7a93c147
      peelar till den commiten; matt 2026-12-29 med git rev-parse windows-2026.12.29 och git rev-parse windows-2026.12.29^{commit},
      och grinden skriver samma sha i sin egen `upstream :`-rad)
  O = var bas, den levererade portens HEAD = 3945b5437a9c0f4fe5df9c2251b5a06558b86c8c pa grenen port/windows-2026.12.29
  R = vastra referenstrada (OurRef) = b42fd2a07d514e5b7953ce931f5d2dd61d7a9c67
  F = forkpunkten = a93eee5608a35e4e0b14cfccceee3146f402259e
  F ar forefader till T: `git merge-base --is-ancestor F T` = sant (matt 2026-12-29 mot den nya basen)

Matning (allt mot ref:er, aldrig mot donor arbetstrad, som star med en staged
merge pa 1676 filer):

  git diff --diff-filter=A --name-only T R                 = 504 tillagda filer (matt 2026-12-29 mot den nya basen; pa windows-2026.12.11 var talet 456)
  git diff --diff-filter=A --name-only T O                 = 224 tillagda filer (matt 2026-12-29; detta ar inventariets mangd, och grinden skriver den som 'tillagda(T..R)=224')
  git ls-tree -r --name-only R                             = 3111 filer
  git ls-tree -r --name-only T                             = 4679 filer (matt 2026-12-29; pa 12.11-basen 3615)
  manifest 1: `### <path>`-sektioner                       = 62 unika (matt 2026-12-29: 65 `### `-rader i manifest 1, varav tre sokvag ar dubbla - apps/serve/main.cpp, src/models/CMakeLists.txt, src/ops/CMakeLists.txt - alltsa 62 unika; samma definition som grindens heading_paths(): en rad som borjar med '### ', strippad. For 12.11-basen var talen 66 rader och 63 unika; skillnaden ar den ena rad som ar struken for denna basen, `### include/infernix/types.h`, dokumenterad i manifest 1:s avsnitt `## Kanda luckor och strukna rader pa bas windows-2026.12.29`)
  varav filer som ocksa ar tillagda                        = 20 (matt 2026-12-29 mot bas windows-2026.12.29, kommandot nedan; grinden skriver samma tal ut som 'manifest 1-tackning=20' i varje korning; varav COVERED_BY_MANIFEST_1 18, KEEP_OURS_IN_MANIFEST_2 2, DUPLICATE_OF 0, ingen egen post 0. Pa 12.11-basen var talet 22: de tva som da var rader med egen rubrik, src/models/qwen3_5/frontend/tokenizer.cpp och src/models/qwen4_exp/program/program.h, ar pa denna basen varken rubriker eller tillagda i samma mening och far sin plats i raden nedan)
  varav filer som finns i T (uppstroms agda, ej tillagda)  = 41 (matt 2026-12-29 med kommandot nedan, bade med och utan -M och bade mot 476 och 504 tillagda filer: manifest 1-headings som finns i taggens trad men inte i den tillagda listan. Fore strykningen av manifest 1:s rad for include/infernix/types.h var talet 42, och 42 ar ocksa vad samma kommando ger mot den gamla basen windows-2026.12.11 (matt 2026-12-29 med comm -12 <(TREE 12.11) <(HEAD) | comm -23 - <(ADD 12.11..R)) - sa talet 38 i den tidigare versionen av denna rad var inte reproducerbart pa nagon av baserna, och skiljde sig fran 42 innan nagot basbyte var inblandat. Listan har 41 namn och skrivs ut med kommandot ovan; dar star bland annat src/serve/serve_options.h, src/serve/serve_options.cpp, src/models/qwen4/program/program.{h,cpp}, program_impl.h, src/runtime/engine/engine.cpp och src/media/decode/png_decode.h, det vill siga de filer 12.29 ager och dar var leg har sin plats. Det tidigare vardet 39 var ett kvarlamnat tal fran 61-rubrikseran: 21 + 39 blev aldrig 63)
  varav filer som varken ar tillagda eller finns i T       = 1 (matt 2026-12-29; 20 + 41 + 1 = 62, sa varje rubrik har en plats i kraften och inget huvud lamnas oklassificerat)
  den sistnanda, med matt forklaring                       = src/models/qwen4_exp/program/elastic_kv.cpp finns inte pa nagon av de tre ref:erna (matt 2026-12-29 med git cat-file -e: nej pa F, nej pa T, nej pa R) och ar en port-if-missing-rad mot taggens src/models/qwen4/program/elastic_kv.cpp, vilket radens egen does: redan sager. De tva andra ur denna grupp pa 12.11-basen, src/models/qwen3_5/frontend/tokenizer.cpp och src/models/qwen4_exp/program/program.h, togs ur listan for att de tas fran den tillagda mangden av renamelparning mot den basen (matt da: git diff --name-status -M T R gav R077 fran src/text/tokenizer.cpp respektive R056 fran src/models/qwen4/program/program.h)
  de 2 KEEP_OURS-posterna av de 20                         = tests/models/qwen4_exp/test_memory_plan.cpp, tests/models/qwen4_exp/tests.cmake (matt 2026-12-29: av 18 KEEP_OURS-poster i `## Undantagna filer` ar det bara dessa 2 som ocksa ar en manifest 1-rubrik for den sokvagen de faktiskt bars pa; de ovriga 16 har ingen rubrik och tas ur inventariet som undantag, inte som tackning. Med rak namnforing ramsas aven src/models/qwen4_exp/program/program.cpp och program_impl.h upp, men manifest 1:s rubriker heter src/models/qwen4/program/program.cpp respektive program_impl.h pa den filen 12.29 ager, sa bokstavligt ar talet 2, inte 4)
  kommandon for siffrorna ovan                             = kor i port-arbetsgrenen (den delar objektbas med donor), M1 = manifest 1 och M3 = denna fil; HEAD = grep '^### ' M1 | sed 's/^### //; s/[[:space:]]*$//; s/\r$//' | sort -u; ADD = git diff --diff-filter=A --name-only T R | sed 's/\r$//' | sort -u; TREE = git ls-tree -r --name-only T | sed 's/\r$//' | sort -u
    comm -12 <(ADD) <(HEAD) | wc -l                          = 20 (matt 2026-12-29 mot T=windows-2026.12.29, bade med och utan -M; pa 12.11-basen 22)
    comm -12 <(TREE) <(HEAD) | comm -23 - <(ADD) | wc -l     = 41 (matt 2026-12-29, bade med och utan -M; 42 fore strykningen av manifest 1:s types.h-rad, och talet 38 i den tidigare versionen ar inte reproducerbart pa nagon av baserna)
    comm -23 <(HEAD) <(cat <(TREE) <(ADD) | sort -u) | wc -l = 1 (matt 2026-12-29; pa 12.11-basen 3, och summan 20 + 41 + 1 = 62 ar varje rubrik klassificerad)
    for KOD i SPIKE_EXPERIMENTAL DESIGN_DOC COVERED_BY_MANIFEST_1 KEEP_OURS_IN_MANIFEST_2 DUPLICATE_OF RESEARCH_NOTE: grep -c "^    reason: $KOD$" M3 = 175 / 35 / 18 / 18 / 1 / 5 (matt 2026-12-29; de sex koderna ar sammantaget 252 = antalet poster i `## Undantagna filer`, och `## Undantagna fran ankare` bar ANKARTOM, sa grepen ar exakt per sektion. De fyra DESIGN_DOC-poster som lades till 2026-12-29 ar manifesten och planfilen som saknades i inventariet)

Klassificering per kod (sluten mangd, en post per sokvag, inga wildcard-poster):

  SPIKE_EXPERIMENTAL                   175
  DESIGN_DOC                           35
  COVERED_BY_MANIFEST_1                18
  KEEP_OURS_IN_MANIFEST_2              18
  DUPLICATE_OF                         1
  RESEARCH_NOTE                        5

Redovisning (matt av detta skript, ej asiktat):

  Bas windows-2026.12.29 (denna korningen): rader (191) + undantag (252) + ankare-undantag (2) = 445 poster, och grindens egen raktning i .agent/upstream-check/t53-seam-gate-1229-2.log.txt ar `ordinary=191 exempt=252 total expected=192 verified=190 missing=0 unexpected=1`, dar den enda unexpected ar apps/image/main.cpp (agarens parkerade produktbeslut, raden far sta, och den ar darfor ocksa korningens enda `BROKEN ours-only ... file absent at 3945b5437`). Tillagda filer for denna basen ar 224 (matt med `git diff --diff-filter=A --name-only windows-2026.12.29 3945b5437`), varav 32 tas ur inventariet som egna undantag och 20 tackt av manifest 1:s rubriker, varfor expected ar 192.

  Bas windows-2026.12.11 (den levererade, for following): rader (210) + undantag (252) + ankare-undantag (2) = 464 poster, grindens raktning `ordinary=210 exempt=252 total expected=211 verified=208 missing=0 unexpected=1` i .agent/upstream-check/t50-seam-gate-part2.log.txt. De 19 rader som skiljer 210 fran 191 ar strukna for denna basen och listas fil for fil, med matt R-blob per fil, i stycket `## Strukna rader for basen windows-2026.12.29`. De tidigare siffrorna 206 / 248 / 456 gallde den da standinge listan av tillagda filer; da var kommandot `git diff --diff-filter=A --name-only windows-2026.12.11 fbebb0c02` 252 rader, varav 41 togs ur inventariet som undantag eller manifest 1-tackning (matt da: manifest 1-tackning=20, egna undantag=41, expected=211). Flyttade 2026-12-14: 15 rader ur slakten blev undantag med bucket (14 KEEP_OURS_IN_MANIFEST_2, 1 DUPLICATE_OF), 4 filer redan undantagna bytte bara anledning
  parvisa snitt: rader x undantag = 0, rader x ankare-undantag = 0, undantag x ankare-undantag = 0 (dubletter i filen: 0)
  union = den tillagda listan: ja for bas windows-2026.12.29, symmetrisk differens 1 (matt 2026-12-29: de 191 raderna plus de 2 ankare-undantagen mot de 192 forvantade, och den enda posten som inte motes ar apps/image/main.cpp, agarens parkerade produktbeslut; pa 12.11-basen var differensen 0 for raderna och 1 for den samma parkerade filen)

Flaggor och avikelser:

  F-kontroll: pastaendet `introducerad efter F` ar matt mot F for **alla** poster
  (faltet `F:` i bevisen). 23 av de tillagda filerna fanns redan pa F - de ar
  tillagda mot T for att uppstroms tagit bort dem efter F, inte for att vi skapade
  dem. De ar inte fork-only i historisk mening; raden sager vad som galler nu.
  Avvikelse 1: de 41 filerna i manifest 2:s sektion `## Manifest 3` ar **inte**
  tillagda filer. Matt: 41/41 finns i T, 0/41 i den tillagda listan, 0/41 i copy-set.
  De kan darfor inte vara `## Undantagna fran ankare`: grinden kravar franvaro i T
  och copy-set-medlemskap pa den listan, och bada kraven kan en uppstroms agd fil
  aldrig uppfylla. De star i en egen sektion, `## Ankare-undantag fran manifest 2`,
  med SHA-256 per fil, och ags av manifest 2. Se rapporten, avsnittet `Beslut som
  strider mot briefen ordagrant`.
  Avvikelse 2: copy-set regenererades med det stodda granssnittet, men generatorn
  laser fran arbetstradet. Matt: 8 av dess 187 poster pekar pa `tests/models/qwen4/*
  som inte finns i R (vastra trader heter dem `tests/models/qwen4_exp/*`). De 8
  R-korrekta namnen finns kvar i listan; deviationen ar listad i copy-set-sektionen
  och i rapporten, inte tyst rensad.

Grindkommandon som verifierar det har manifestet finns i `## Urval` langre ner och i
Task 3-rapporten.

## Radformatet (bindande, ordagrant fran Task 1)

En rad = nycklar med exakt fyra ledande blanksteg: `file:`, `category:`, `hunks:`,
`anchors:`, `does:`. Bevisraden ar 6-indragna fortsattningsrader under `does:`.
Det finns ingen `bevis:`-nyckel: en okand nyckel pa fyra blanksteg ar ett
strukturellt fel (exit 2). `anchors:` har minst en token per rad, varje token matt
i `git show R:<path>` med antal forekomster i bevisen. `hunks: 1` for en tillagd
fil = hela filen ar ett addition mot T (T har ingen version av den), vilket ar det
matta hunk-antalet for en ny fil.

Undantagssektionerna har en egen regel (exit 2): varje post under `## Undantagna filer`
och `## Undantagna fran ankare` maste ba en `category:`-nyckel med det varde sektionen
tillater - `ours-only` for manifest 3, for att sektionerna klassificerar en fil porten
LAGGER till. (Manifest 2:s keep-ours-poster i samma sektionsnamn bar bucketvardet
`fork-leg`/`fork-owns`, vilket deras `does:`-rad pastar; reason-koden ar vad som skiljer
at dem.) Nyckeln ar inert i de sektionerna - radloopen hoppar over dem - sa ett varde
ingen provtar vore ett dokumenterat beslut grinden aldrig kontrollerar, och det ar ett
strukturellt fel, inte en fotnot.

Formen ar ocksa strukturell (exit 2), inte en tryckbar varning: ett manifest som bar
nagon av de tre inventariesektionerna maste ha igenkanda `## Familj:`-sektioner med
rader som stanger inventariet, och bada kontrakten `feature: clamp` och
`feature: image` (namngivna ett stalle i grinden). Matt i round 1: att ta bort de tva
`## Featurekontrakt`-raderna, och att gora det tillsammans med att byta namn pa de 15
`## Familj:`-rubrikerna, gav `VERDICT: OK` med `inventory : SKIP stangningskontroll` i
bada copy-set-lagen. Stangningen ar hela poangen med att detta ar ett avtal och inte en
lista, sa den kan inte forsvinna genom att rubrikerna forsvinner.

Ankarna ar kravda pa att vara filunika. Ett ord som `void`, `main` eller
`check` finns i 800-2600 filer i R och skulle lata grinden godkanna en fil vars
innehall bytts ut. Varje ankare har difor mattats mot hela tradet: tier A = token
forekommer inte i T nagonstans (fork-introducerad text, starkaste faset), tier B =
token forekommer i hogst 60 filer i R. Granen ar matt: filunika identifierare
ligger pa 5-51 (ForwardFastPaths 7, uses_a8 21, launch_a16 34, infernix_serve 51),
generiska pa 248-2560 (Model 248, sources 362, check 852, main 1156, int 2560).

## Familjer

Ordning: de namnda familjerna forst, sedan de matskalan ger. Varje tillagd fil
hamnar i exakt en familj (matt ovan: familjerna ar en partition av raderna).

Rubrikerna ar strukturella, inte fri text: grinden kanner bara igen `## Familj:` som
inventariesektion, och ett manifest 3 som inte har nagon igenkand familj ar ett
strukturellt fel (exit 2) - inte en korning som trycker stangningskontrollen som SKIP.
Pa bas windows-2026.12.11 var de 18 rubrikerna matt till 210 rader mellan sig (grindens
egen rakning ordinary=210). Pa bas windows-2026.12.29 ar det 12 rubriker med 195 rader
(matt 2026-12-30 med grindens egen parser och i dess egen raktning ordinary=195; efter
2026-12-29-strykningen var det 11 rubriker med 191 rader, ordinary=191; de sju
rubriker som da forsvann ar de sju som blev tomma, listade i stycket `## Strukna rader for
basen windows-2026.12.29` nedan, och en av dem, fp8_shapes, aterstallades 2026-12-30); att byta namn pa de kvarvarande vore att ta inventariet
ur grinden. De tva rubriker som lades till 2026-12-29, pa den gamla basen, ar
`vae_decoder_guards` och `prompt_enhancer`; den tredje av de da namnda,
`inkling2_thinking_capacity`, ar nu struken for att filen inte finns i 3945b5437.

## Strukna rader for basen windows-2026.12.29

De 15 raderna nedan stod i inventariet pa bas windows-2026.12.11 och ar strukna
2026-12-29, mot bas windows-2026.12.29 och var bas 3945b5437. Matt for varje fil med
grindens egen primitiv, och for alla 15 ar alla tre svaren samma:

  git cat-file -e 3945b5437:<sokvag>            -> nej, filen finns inte i var bas
  git cat-file -e windows-2026.12.29:<sokvag>   -> nej, filen finns inte i uppstroms bas
  git diff --diff-filter=A --name-only windows-2026.12.29 3945b5437 -> ingen traff

En `ours-only`-rad ar ett pastand om en fil som finns hos oss och saknas hos uppstroms,
och grinden prover det pa ref:er, aldrig i arbetstradet. En fil som inte finns i 3945b5437
kan darfor inte sta som rad: grinden skriver `BROKEN ours-only ... file absent at 3945b5437`
och, for inventariets del, `UNEXPECTED inventory`. Raderna kan inte repareras, de maste ga.

Varfor lane inte ager filerna (det ar ett bildbeslut i denna omgangen, inte en brist i
porten): de ar donorns fork-sida av arbetet utanfor bildbenet - expertprofilen, q8- och
fp8-formerna, narrow-expert-kernels, hyper connection-insektionen, machine calibration:s
.kalla, mxfp8-konverteringen, inkling2-testet for thinking capacity, kvantiseringsbyggaren
och patch-serie-verktyget. 12.29-omgangen bar inte over dem, och ingen av dem ar en bildfil:
nagon av dem namns varken av manifest 1, manifest 2:s bildleg, kontrakten eller copy-set.
For alla 19 ar filen bara narvarande i R (b42fd2a07d51), med undantag av
tests/models/inkling2/test_thinking_capacity.cpp, som inte heller finns i R (matt: git
cat-file -e R:den filen = nej) och som skrevs under 12.11-omgangen.

Per fil, med R-blobben (git rev-parse R:<sokvag>, forsta 16 tecknen):

  src/core/machine_calibration.cpp :: R-blob 1ea84981a0547aa6 :: slakt machine_calibration (3 filer -> 2; .h och testet finns hos oss och star kvar)
  src/ops/hyper_connection/hyper_connection_inject.cuh :: R-blob e9e27ed5ae7a67c1 :: slakten hyper_connection tom (1 fil -> 0), rubriken borttagen
  src/ops/linear/q8/q8_f16acc.cu :: R-blob 2b64b7eb61f6492b :: slakten q8_f16acc tom (2 -> 0), rubriken borttagen
  src/ops/linear/q8/q8_f16acc.h :: R-blob 6f5398edfc57c8b1 :: som ovan
  src/ops/offloaded_sparse_moe/cuda/narrow_expert.cu :: R-blob 47f183c56eef47d6 :: slakten narrow_expert tom (2 -> 0), rubriken borttagen
  src/ops/offloaded_sparse_moe/cuda/narrow_expert.h :: R-blob 9545420e8d92e489 :: som ovan
  src/runtime/expert_offload/expert_profile.cpp :: R-blob a7470ab01bd10523 :: slakten expert_profile tom (5 -> 0), rubriken borttagen
  src/runtime/expert_offload/expert_profile.h :: R-blob 6c235b999b964de2 :: som ovan
  tests/convert/test_expert_profile.py :: R-blob 2fa0e799e59ce601 :: som ovan
  tools/artifact/expert_profile.py :: R-blob 528f653e16658e3c :: som ovan
  tools/expert_cache_replay/profile.py :: R-blob 410997beabe810b1 :: som ovan
  tools/convert/quantization/mxfp8.py :: R-blob b2d419f1c9bcc939 :: slakt mxfp8 (2 filer -> 1; tests/convert/quantization/test_mxfp8.py finns hos oss och star kvar)
  tools/image_lane_patch_series.py :: R-blob 5c1a5f2465b2d978 :: slakten clamp tom (1 fil -> 0), rubriken borttagen; den ar inte bildbenet, och clamp-benet i kalla ags av manifest 2 och av featurekontraktet clamp
  tests/models/inkling2/test_thinking_capacity.cpp :: finns ej i R :: slakten inkling2_thinking_capacity tom (1 fil -> 0), rubriken borttagen
  tools/prompt_enhancer/build_quantized.py :: R-blob 4d0f0c592683b950 :: slakt image_serve (30 filer -> 29); pe_worker.py och verktygskedjan kring den finns hos oss

Slaktbokforing (matt med grindens egen rakning av `    file:`-rader under `## Familj:`-
rubrikerna): 18 rubriker med 210 rader pa 12.11-basen -> 11 rubriker med 191 rader efter
2026-12-29-strykningen -> 12 rubriker med 195 rader efter 2026-12-30 (matt 2026-12-30).
De rubriker som togs bort ar q8_f16acc, narrow_expert, hyper_connection, expert_profile,
clamp och inkling2_thinking_capacity. Fler strykningar an mottagaren: fp8_shapes togs bort
2026-12-29 for att ingen kontraktst namnde filerna, och aterstallades 2026-12-30 efter att
ha matt att bildvagen behover dem (se familjen fp8_shapes nedan for beviset).

## Familj: fp8_shapes (4 filer)

Aterstallade 2026-12-30. De fyra raderna star i lanets manifest pa bas windows-2026.12.11 och
stod i inventariet dar; de struks 2026-12-29 for att ingen av var kontraktst namnde dem. Det
pastandet ar mattmotagt: spelningen `src/ops/linear/fp8/fp8_dispatch.cpp` tar emot dem i
kShapes-tabellen, huvudfilen `src/models/qwen_image/image_pipeline.cu` och testet
`tests/test_image_device_need.cpp` namner formerna, och utan dem kastar bildvagen
`fp8 linear: unsupported shape`, vilket servern svarar pa /v1/images/generations och
/v1/images/edits med 500 image_request_unservable (matt i blackoutfonstret t74 2026-12-30
09:31, request-loggen requests-swift15-auto.jsonl, server_instance_id serve-33836-...).
Filerna ar kopierade byte-identiska fran lanet, SHA-256 per fil nedan.

    file: src/ops/linear/fp8/shapes/n1024_k4096.cu
    category: ours-only
    hunks: 1
    anchors: Fp8SimtActivationAccess, launch_a16, uses_a8
    does: CUDA-kalla for n1024_k4096.cu; familj fp8_shapes
      R: present, T: absent, F: absent; ankaret matt i git show R:src/ops/linear/fp8/shapes/n1024_k4096.cu (Fp8SimtActivationAccess=1 forekomster; launch_a16=2 forekomster; uses_a8=2 forekomster)
      ankartier B (T-forekomster 15,37,17, R-spridning 19,34,21)
      referenser fran inkluderade targets: src/ops/linear/fp8/sources.cmake
      genererad CMake-metadata: src/ops/infernix_ops.vcxproj
      storlek 1969 bytes, 32 rader, SHA-256 3a047d923425ed82

    file: src/ops/linear/fp8/shapes/n12288_k4096.cu
    category: ours-only
    hunks: 1
    anchors: Fp8SimtActivationAccess, launch_a16, uses_a8
    does: CUDA-kalla for n12288_k4096.cu; familj fp8_shapes
      R: present, T: absent, F: absent; ankaret matt i git show R:src/ops/linear/fp8/shapes/n12288_k4096.cu (Fp8SimtActivationAccess=1 forekomster; launch_a16=2 forekomster; uses_a8=2 forekomster)
      ankartier B (T-forekomster 15,37,17, R-spridning 19,34,21)
      referenser fran inkluderade targets: src/ops/linear/fp8/sources.cmake
      genererad CMake-metadata: src/ops/infernix_ops.vcxproj
      storlek 1944 bytes, 32 rader, SHA-256 eceae744237bbffd

    file: src/ops/linear/fp8/shapes/n4096_k12288.cu
    category: ours-only
    hunks: 1
    anchors: Fp8SimtActivationAccess, launch_a16, uses_a8
    does: CUDA-kalla for n4096_k12288.cu; familj fp8_shapes
      R: present, T: absent, F: absent; ankaret matt i git show R:src/ops/linear/fp8/shapes/n4096_k12288.cu (Fp8SimtActivationAccess=1 forekomster; launch_a16=2 forekomster; uses_a8=2 forekomster)
      ankartier B (T-forekomster 15,37,17, R-spridning 19,34,21)
      referenser fran inkluderade targets: src/ops/linear/fp8/sources.cmake
      genererad CMake-metadata: src/ops/infernix_ops.vcxproj
      storlek 1930 bytes, 32 rader, SHA-256 13eb75a19cf3d37f

    file: src/ops/linear/fp8/shapes/n4096_k4096.cu
    category: ours-only
    hunks: 1
    anchors: Fp8SimtActivationAccess, launch_a16, uses_a8
    does: CUDA-kalla for n4096_k4096.cu; familj fp8_shapes
      R: present, T: absent, F: absent; ankaret matt i git show R:src/ops/linear/fp8/shapes/n4096_k4096.cu (Fp8SimtActivationAccess=1 forekomster; launch_a16=2 forekomster; uses_a8=2 forekomster)
      ankartier B (T-forekomster 15,37,17, R-spridning 19,34,21)
      referenser fran inkluderade targets: src/ops/linear/fp8/sources.cmake
      genererad CMake-metadata: src/ops/infernix_ops.vcxproj
      storlek 1939 bytes, 32 rader, SHA-256 7e423e95b73b8b41

## Familj: rope_c64 (6 filer)

    file: include/infernix/ops/rope_c64.h
    category: ours-only
    hunks: 1
    anchors: rope_c64, kImageJointMaxTokens
    does: header for rope_c64.h; familj rope_c64
      R: present, T: absent, F: absent; ankaret matt i git show R:include/infernix/ops/rope_c64.h (rope_c64=2 forekomster; kImageJointMaxTokens=1 forekomster)
      ankartier A (T-forekomster 0,0, R-spridning 37,13)
      referenser fran inkluderade targets: inga i CMake (96 CMake-filer i R sokta pa filnamn och sokvag)
      ovriga referenser fran R: docs/maintainer/image-lane.copy-set.json, src/models/qwen_image/dit_block.cpp, src/models/qwen_image/image_device_need.h, src/models/qwen_image/image_pipeline.cu, src/ops/rope_c64/rope_c64.cpp
      storlek 1948 bytes, 38 rader, SHA-256 3dc55b8c9487a9ff

    file: src/ops/rope_c64/launch.cu
    category: ours-only
    hunks: 1
    anchors: rope_c64_launch
    does: CUDA-kalla for launch.cu; familj rope_c64
      R: present, T: absent, F: absent; ankaret matt i git show R:src/ops/rope_c64/launch.cu (rope_c64_launch=1 forekomster)
      ankartier A (T-forekomster 0, R-spridning 3)
      referenser fran inkluderade targets: src/ops/attn_dit_joint/sources.cmake, src/ops/dit_adaln/sources.cmake, src/ops/kv_cache/sources.cmake, src/ops/rmsnorm_rope/sources.cmake, src/ops/rope_c64/sources.cmake, src/ops/softmax_attention/sources.cmake
      ovriga referenser fran R: bench/ops/bf16_flash_next_sweep.cu, bench/ops/fp8_flash_next_sweep.cu, bench/ops/mxfp8_flash_next_sweep.cu, docs/maintainer/image-lane.copy-set.json, docs/maintainer/qwen3_8-flash-next-design.md
      genererad CMake-metadata: src/ops/infernix_image_ops.vcxproj, src/ops/infernix_nvfp4_non_rdc.vcxproj, src/ops/infernix_ops.vcxproj
      storlek 2540 bytes, 59 rader, SHA-256 b779d00331970d8a

    file: src/ops/rope_c64/launch.h
    category: ours-only
    hunks: 1
    anchors: rope_c64_launch
    does: header for launch.h; familj rope_c64
      R: present, T: absent, F: absent; ankaret matt i git show R:src/ops/rope_c64/launch.h (rope_c64_launch=1 forekomster)
      ankartier A (T-forekomster 0, R-spridning 3)
      referenser fran inkluderade targets: inga i CMake (96 CMake-filer i R sokta pa filnamn och sokvag)
      ovriga referenser fran R: bench/ops/gated_delta_net_bench.cu, bench/ops/kimi_delta_attention_bench.cu, bench/ops/sliding_window_attention_bench.cu, docs/maintainer/image-lane.copy-set.json, docs/maintainer/qwen3_8-flash-next-design.md
      storlek 306 bytes, 14 rader, SHA-256 658996505e7110f2

    file: src/ops/rope_c64/rope_c64.cpp
    category: ours-only
    hunks: 1
    anchors: rope_c64, image_joint_range_message, require_head_tensor, require_geometry
    does: kallfil for rope_c64.cpp; familj rope_c64
      R: present, T: absent, F: absent; ankaret matt i git show R:src/ops/rope_c64/rope_c64.cpp (rope_c64=13 forekomster; image_joint_range_message=1 forekomster; require_head_tensor=3 forekomster; require_geometry=3 forekomster)
      ankartier A/B (T-forekomster 0,0,0,3, R-spridning 37,6,1,5)
      referenser fran inkluderade targets: src/ops/rope_c64/sources.cmake
      ovriga referenser fran R: docs/maintainer/image-lane.copy-set.json, docs/research/2026-11-14-image-plugin-grok-review-verified.md, docs/superpowers/specs/2026-10-31-image-edit-operating-point-design.md, docs/superpowers/specs/2026-10-31-image-edit-qwen21-parity-roadmap.md, docs/superpowers/specs/2026-11-14-image-family-plugin-design.md
      genererad CMake-metadata: src/ops/infernix_image_ops.vcxproj
      storlek 3347 bytes, 92 rader, SHA-256 8703db716311b936

    file: src/ops/rope_c64/sources.cmake
    category: ours-only
    hunks: 1
    anchors: infernix_image_ops
    does: byggregistrering for sources.cmake; familj rope_c64
      R: present, T: absent, F: absent; ankaret matt i git show R:src/ops/rope_c64/sources.cmake (infernix_image_ops=1 forekomster)
      ankartier A (T-forekomster 0, R-spridning 10)
      referenser fran inkluderade targets: plugins/image/CMakeLists.txt, src/models/CMakeLists.txt, src/models/qwen4_exp/program_sources.cmake, src/ops/CMakeLists.txt, src/ops/linear/sources.cmake, src/serve/CMakeLists.txt
      ovriga referenser fran R: docs/maintainer/build-system.md, docs/maintainer/image-integration-points.md, docs/maintainer/image-lane.copy-set.json, docs/maintainer/op-development.md, docs/maintainer/qwen3_8-flash-next-design.md
      genererad CMake-metadata: ZERO_CHECK.vcxproj, src/models/infernix_expert_offload_cache.vcxproj, src/models/infernix_model_loading.vcxproj, src/models/infernix_model_runtime.vcxproj
      storlek 127 bytes, 4 rader, SHA-256 4a608dd832cec470

    file: tests/ops/test_rope_c64.cu
    category: ours-only
    hunks: 1
    anchors: run_single_random, from_bf16, run_pair
    does: CUDA-kalla for test_rope_c64.cu; familj rope_c64
      R: present, T: absent, F: absent; ankaret matt i git show R:tests/ops/test_rope_c64.cu (run_single_random=3 forekomster; from_bf16=8 forekomster; run_pair=5 forekomster)
      ankartier A/B (T-forekomster 0,3,5, R-spridning 1,25,4)
      referenser fran inkluderade targets: tests/ops/image_lane.tests.cmake
      ovriga referenser fran R: docs/maintainer/image-lane.copy-set.json
      genererad CMake-metadata: tests/infernix_rope_c64_test.vcxproj
      storlek 8742 bytes, 207 rader, SHA-256 292b3276098b9116

## Familj: machine_calibration (2 filer)

    file: src/core/machine_calibration.h
    category: ours-only
    hunks: 1
    anchors: INFERNIX_TMP_MACHINE_CALIBRATION, MachineCalibration
    does: header for machine_calibration.h; familj machine_calibration
      R: present, T: absent, F: absent; ankaret matt i git show R:src/core/machine_calibration.h (INFERNIX_TMP_MACHINE_CALIBRATION=1 forekomster; MachineCalibration=3 forekomster)
      ankartier A (T-forekomster 0,0, R-spridning 8,7)
      referenser fran inkluderade targets: inga i CMake (96 CMake-filer i R sokta pa filnamn och sokvag)
      ovriga referenser fran R: docs/maintainer/image-lane.copy-set.json, src/core/machine_calibration.cpp, src/core/temporary_switches.cpp, src/models/qwen4_exp/program/program_impl.h, src/runtime/expert_offload/expert_offload.cpp
      storlek 2837 bytes, 62 rader, SHA-256 6aaa7d260c70d931

    file: tests/test_machine_calibration.cpp
    category: ours-only
    hunks: 1
    anchors: infernix_machine_calibration_test
    does: kallfil for test_machine_calibration.cpp; familj machine_calibration
      R: present, T: absent, F: absent; ankaret matt i git show R:tests/test_machine_calibration.cpp (infernix_machine_calibration_test=1 forekomster)
      ankartier A (T-forekomster 0, R-spridning 3)
      referenser fran inkluderade targets: tests/cmake/CoreTests.cmake
      ovriga referenser fran R: docs/maintainer/image-lane.copy-set.json
      genererad CMake-metadata: tests/infernix_machine_calibration_test.vcxproj
      storlek 2691 bytes, 60 rader, SHA-256 8fcf611ac588703d

## Familj: mxfp8 (1 filer)

    file: tests/convert/quantization/test_mxfp8.py
    category: ours-only
    hunks: 1
    anchors: test_fp8_group_maxabs_quantizes_one_parent_from_its_bf16_inputs, test_the_encoder_refuses_an_unrepresentable_or_malformed_source, test_a_gaussian_matrix_stays_under_the_measured_relative_error, test_exactly_representable_weights_round_trip_bit_exactly
    does: Python-verktyg for test_mxfp8.py; familj mxfp8
      R: present, T: absent, F: absent; ankaret matt i git show R:tests/convert/quantization/test_mxfp8.py (test_fp8_group_maxabs_quantizes_one_parent_from_its_bf16_inputs=1 forekomster; test_the_encoder_refuses_an_unrepresentable_or_malformed_source=1 forekomster; test_a_gaussian_matrix_stays_under_the_measured_relative_error=1 forekomster; test_exactly_representable_weights_round_trip_bit_exactly=1 forekomster)
      ankartier A (T-forekomster 0,0,0,0, R-spridning 1,1,1,1)
      referenser fran inkluderade targets: inga i CMake (96 CMake-filer i R sokta pa filnamn och sokvag)
      ovriga referenser fran R: docs/maintainer/image-lane.copy-set.json
      storlek 10446 bytes, 201 rader, SHA-256 de82551f0c5be190

## Familj: qwen4_exp (14 filer)

    file: include/infernix/image/device_lease.h
    category: ours-only
    hunks: 1
    anchors: device_lease, expert_pool_frozen_by_lease, ImageYieldLeaseToken, DeviceVramSnapshot
    does: header for device_lease.h; familj qwen4_exp
      R: present, T: absent, F: absent; ankaret matt i git show R:include/infernix/image/device_lease.h (device_lease=4 forekomster; expert_pool_frozen_by_lease=1 forekomster; ImageYieldLeaseToken=3 forekomster; DeviceVramSnapshot=3 forekomster)
      ankartier A (T-forekomster 0,0,0,0, R-spridning 12,13,4,4)
      referenser fran inkluderade targets: inga i CMake (96 CMake-filer i R sokta pa filnamn och sokvag)
      ovriga referenser fran R: docs/maintainer/image-integration-points.md, docs/maintainer/image-lane.copy-set.json, docs/superpowers/plans/2026-11-14-image-family-plugin.md, include/infernix/image/yield_types.h, src/models/qwen4_exp/program/program_impl.h
      storlek 19984 bytes, 264 rader, SHA-256 2ba72f98b9a18412


    file: tests/models/qwen4_exp/test_fast_paths.cpp
    bucket: HISTORY_UNRESOLVED
    category: ours-only
    hunks: 1
    anchors: ExpertA4ResidualDecode
    does: kallfil for test_fast_paths.cpp; familj qwen4_exp
      R: present, T: absent, F: absent; ankaret matt i git show R:tests/models/qwen4_exp/test_fast_paths.cpp (ExpertA4ResidualDecode=4 forekomster)
      ankartier B (T-forekomster 5, R-spridning 5)
      referenser fran inkluderade targets: tests/models/qwen3_5/tests.cmake, tests/models/qwen4_exp/tests.cmake
      genererad CMake-metadata: tests/infernix_qwen3_5_fast_paths_test.vcxproj, tests/infernix_qwen4_exp_fast_paths_test.vcxproj, tests/infernix_qwen4_fast_paths_test.vcxproj
      storlek 32771 bytes, 429 rader, SHA-256 34ad7b3188a8030e
      bucket HISTORY_UNRESOLVED (matt): filen finns inte pa F, och taggen har tests/models/qwen4/test_fast_paths.cpp, tillagd av uppstroms commit 817f4395b (matt: `git log --format=%h --diff-filter=A -1 windows-2026.12.11 -- tests/models/qwen4/test_fast_paths.cpp`)
      port (matt 2026-12-15): registrationen ovan (tests/models/qwen4_exp/tests.cmake:182) nar inget bygge i port-tradet - ingen CMake-fil inkluderar den filen (grep "qwen4_exp/tests.cmake" over *.cmake och CMakeLists.txt traffar bara kommentarer), och build-windows/tests/CTestTestfile.cmake har 0 poster for infernix_qwen4_exp_fast_paths_test. Kallan ar ompointad fran det borttagna src/models/qwen4_exp/program/ till den kommilerade src/models/qwen4/program/fast_paths.h och infernix::models::qwen4 av 6893ce014 (da 32757 bytes, 429 rader; R-pinnet ovan ar R-blobben och sta; texten i filen ar efter fix round 1 32781 bytes). Suiten ar tackningen for den fast-path-kvalificeringstabell som taggens src/models/qwen4/program/fast_paths.cpp inte for (donor-blobben 57631 bytes, git diff --no-index --stat mot den kommilerade: 732 insattningar / 57 borttag); den matts bygd, lankad och korad med exit 1 och 28 fajande kontroller, mot samma bibliotek dar taggens egen infernix_qwen4_fast_paths_test gar i exit 0. Den ar alltsa redo att koras den dag sinen ympas, och kravet lever i raden for tests/models/qwen4/tests.cmake i manifest 2.

    file: tests/models/qwen4_exp/test_gate_launch_window_real.cpp
    category: ours-only
    hunks: 1
    anchors: infernix_qwen4_exp_gate_launch_window_real_test, synthetic_tokens, run_watchdog, run_mode
    does: kallfil for test_gate_launch_window_real.cpp; familj qwen4_exp
      R: present, T: absent, F: absent; ankaret matt i git show R:tests/models/qwen4_exp/test_gate_launch_window_real.cpp (infernix_qwen4_exp_gate_launch_window_real_test=2 forekomster; synthetic_tokens=7 forekomster; run_watchdog=3 forekomster; run_mode=3 forekomster)
      ankartier A/B (T-forekomster 0,14,0,4, R-spridning 2,6,1,5)
      referenser fran inkluderade targets: tests/models/qwen4_exp/tests.cmake
      ovriga referenser fran R: docs/maintainer/image-integration-points.md, src/models/qwen4_exp/program/program_impl.h
      genererad CMake-metadata: tests/infernix_qwen4_exp_gate_launch_window_real_test.vcxproj
      storlek 14879 bytes, 281 rader, SHA-256 37efbe3ae0726b03
      ingen T-motsvarighet (varken tests/models/qwen4_exp/test_gate_launch_window_real.cpp eller tests/models/qwen4/test_gate_launch_window_real.cpp finns i taggen), filen ar skapad av grenen: raden far sta som ours-only utan bucket (matt med `git ls-tree -r --name-only windows-2026.12.11 -- <path>`)
      port (matt 2026-12-15): registrationen ovan (tests/models/qwen4_exp/tests.cmake:87) nar inget bygge i port-tradet - ingen CMake-fil inkluderar den filen, och build-windows/tests/CTestTestfile.cmake har 0 poster for infernix_qwen4_exp_gate_launch_window_real_test. Kallan ar ompointad fran det borttagna src/models/qwen4_exp/program/ till den kommilerade src/models/qwen4/program/program_impl.h och infernix::models::qwen4::detail av 9dc81254a (da 14871 bytes, 281 rader; R-pinnet ovan ar R-blobben och sta). Suiten ar tradets enda tackning for n-gram-radgrindens startfonster och far inte tas bort for den skull, men den lankas inte mot den kommilerade Program: de tva statiska gangarna saknas (testet anvander dem fem ganger, raderna 105, 118, 120, 189, 206, och ger 10 fel C2039/C2065), och grinden, dess watchdog och dess vardring saknas ocksa - gate_launch_window_fault, gate_launch_window_stall_ns, check_gate_launch_window_fault, gate_window_log, stop_gate_watchdog och INFERNIX_TMP_GATE_TIMEOUT_MS ar 0 forekomster i port src/ (matt med grep -rl), mot 8, 3, 3, 14, 2 och 4 forekomster hos donatorn pa b42fd2a07 (matt med git grep -o <token> b42fd2a07 -- src | wc -l). Kravet lever i raden for tests/models/qwen4/tests.cmake i manifest 2.



    file: tests/models/qwen4_exp/test_image_interlude_dit_real.cpp
    category: ours-only
    hunks: 1
    anchors: toplevel_time_text_embed_timestep_embedder_linear_1_weight, device_free_bytes, WeightBuf, from_bf16
    does: kallfil for test_image_interlude_dit_real.cpp; familj qwen4_exp
      R: present, T: absent, F: absent; ankaret matt i git show R:tests/models/qwen4_exp/test_image_interlude_dit_real.cpp (toplevel_time_text_embed_timestep_embedder_linear_1_weight=1 forekomster; device_free_bytes=5 forekomster; WeightBuf=7 forekomster; from_bf16=3 forekomster)
      ankartier A/B (T-forekomster 0,0,1,3, R-spridning 5,22,3,25)
      referenser fran inkluderade targets: tests/models/qwen4_exp/image_lane_tests.cmake
      ovriga referenser fran R: docs/maintainer/image-lane.copy-set.json
      genererad CMake-metadata: tests/infernix_qwen4_exp_image_interlude_dit_real_test.vcxproj
      storlek 26769 bytes, 483 rader, SHA-256 fca757ff32fc25d9
      ingen T-motsvarighet (varken tests/models/qwen4_exp/test_image_interlude_dit_real.cpp eller tests/models/qwen4/test_image_interlude_dit_real.cpp finns i taggen), filen ar skapad av grenen: raden far sta som ours-only utan bucket (matt med `git ls-tree -r --name-only windows-2026.12.11 -- <path>`)

    file: tests/models/qwen4_exp/test_image_interlude_dit_real.cu
    category: ours-only
    hunks: 1
    anchors: toplevel_time_text_embed_timestep_embedder_linear_1_weight, transpose_u16_kernel, device_free_bytes, init_from_bits
    does: CUDA-kalla for test_image_interlude_dit_real.cu; familj qwen4_exp
      R: present, T: absent, F: absent; ankaret matt i git show R:tests/models/qwen4_exp/test_image_interlude_dit_real.cu (toplevel_time_text_embed_timestep_embedder_linear_1_weight=1 forekomster; transpose_u16_kernel=2 forekomster; device_free_bytes=5 forekomster; init_from_bits=10 forekomster)
      ankartier A (T-forekomster 0,0,0,0, R-spridning 5,4,22,1)
      referenser fran inkluderade targets: tests/models/qwen4_exp/image_lane_tests.cmake
      ovriga referenser fran R: docs/maintainer/image-lane.copy-set.json, docs/maintainer/qwen-image-2-1-variables.md, src/models/qwen_image/image_pipeline.h, src/models/qwen_image/image_weights.cpp, tests/models/qwen4_exp/test_image_interlude_prod_real.cu
      genererad CMake-metadata: tests/infernix_qwen4_exp_image_interlude_full_real_test.vcxproj
      storlek 51215 bytes, 856 rader, SHA-256 0dc7b4176f4f6551
      ingen T-motsvarighet (varken tests/models/qwen4_exp/test_image_interlude_dit_real.cu eller tests/models/qwen4/test_image_interlude_dit_real.cu finns i taggen), filen ar skapad av grenen: raden far sta som ours-only utan bucket (matt med `git ls-tree -r --name-only windows-2026.12.11 -- <path>`)

    file: tests/models/qwen4_exp/test_image_interlude_failures_real.cu
    category: ours-only
    hunks: 1
    anchors: infernix_qwen4_exp_image_interlude_failures_real_test, check_llm_healthy, device_free_bytes, start_llm_run
    does: CUDA-kalla for test_image_interlude_failures_real.cu; familj qwen4_exp
      R: present, T: absent, F: absent; ankaret matt i git show R:tests/models/qwen4_exp/test_image_interlude_failures_real.cu (infernix_qwen4_exp_image_interlude_failures_real_test=1 forekomster; check_llm_healthy=7 forekomster; device_free_bytes=3 forekomster; start_llm_run=4 forekomster)
      ankartier A (T-forekomster 0,0,0,0, R-spridning 6,2,22,2)
      referenser fran inkluderade targets: tests/models/qwen4_exp/image_lane_tests.cmake
      ovriga referenser fran R: docs/maintainer/image-lane.copy-set.json, docs/maintainer/qwen-image-2-1-variables.md, docs/superpowers/plans/2026-10-21-image-memory-admission.md
      genererad CMake-metadata: tests/infernix_qwen4_exp_image_interlude_failures_real_test.vcxproj
      storlek 20962 bytes, 398 rader, SHA-256 548079d1d2d58070
      ingen T-motsvarighet (varken tests/models/qwen4_exp/test_image_interlude_failures_real.cu eller tests/models/qwen4/test_image_interlude_failures_real.cu finns i taggen), filen ar skapad av grenen: raden far sta som ours-only utan bucket (matt med `git ls-tree -r --name-only windows-2026.12.11 -- <path>`)

    file: tests/models/qwen4_exp/test_image_interlude_hostpin_real.cu
    category: ours-only
    hunks: 1
    anchors: host_pin_granted_bytes, host_pin_pinned_bytes, host_pin_debt_bytes, set_vram_grow_delay
    does: CUDA-kalla for host pin lease-certifieringen; familj qwen4_exp. Kor den produktiva
      Engine::run_image_interlude med ett jobb som namner byte sitt viktcache behover, las grantet ur
      ImageInterludeContext och tierns tva tal ur testing::, och bevittnar att lanet minskar tiern under
      jobbet, att skulden ar noll nar doren oppnas, att tiern ar tillbaka (aterstalld) efter atgarden och att
      chattn genererar exakt samma tokens fore och efter. Skipar med 77 utan INFERNIX_QWEN4_ARTIFACT och utan
      CUDA-enhet, som sina grannar i samma cmake.
      Begaran ar tierns egen page-lockade total, och grantet jamfors med begaran plus interludets margin
      (program.cpp:s kHostPinMargin): pa en maskin med gott om page-lockrum betalar tiern aldrig, och den
      gamla fixturen (2 GiB, grant <= begaran) kunde da aldrig ga igenom (granskningen 2026-12-28).
      R: absent, T: absent, F: absent; ankaret matt i arbetstradet (host_pin_granted_bytes=2 forekomster; host_pin_pinned_bytes=5 forekomster; host_pin_debt_bytes=2 forekomster; set_vram_grow_delay=1 forekomst)
      ankartier A (T-forekomster 0,0,0,0)
      referenser fran inkluderade targets: tests/models/qwen4_exp/image_lane_tests.cmake
      genererad CMake-metadata: tests/infernix_qwen4_exp_image_interlude_hostpin_real_test.vcxproj
      storlek 11354 bytes, 207 rader, SHA-256 55ba2d6700493cf7
      ingen T-motsvarighet (varken tests/models/qwen4_exp/test_image_interlude_hostpin_real.cu eller tests/models/qwen4/test_image_interlude_hostpin_real.cu finns i taggen), filen ar skapad av grenen: raden far sta som ours-only utan bucket (matt med `git ls-tree -r --name-only windows-2026.12.11 -- <path>`)

    file: tests/runtime/test_image_host_pin_lease_facade.cpp
    category: ours-only
    hunks: 1
    anchors: lend_host_pin, return_host_pin, HostPinLeaseToken, host_pin_releasing
    does: kallfil for lease-facadens host-side tester; runtime. Atta rader over en scripting ImageDeviceLease:
      rum forst och bara bristen shrinkas, ett utestende lan nekar ett andra, en pagaende aterleverans nekar
      lan, en tier utan expert-lan ger underskott utan att kasta, och aterleverans ar idempotent och skippar
      noll. De tva sista raderna vaktar over de kritiska punkterna fran granskningen 2026-12-28: ett lan som inte
      lanade ut nagonting (fallet nar maskinen redan har rummet, och fallet ingen tier har) far inte lamna
      nagot utestende ledger, for atterleveransen kor bara for en aktiv token och en ledger som aldrig stangs
      kastar pa alla senare bilder for evigt; och lanet prissatts i tierns egen forandring i pinned_bytes,
      inte i shrink:s returnerade rakning, for shrink lambda forst pageable poster, vars frigorelse okar
      page-lockbudget med noll byte. Ingen GPU, ingen modell: facaden ar len mot en lease som svarar 0 for allt.
      R: absent, T: absent, F: absent; ankaret matt i arbetstradet (lend_host_pin=11 forekomster; return_host_pin=10 forekomster; HostPinLeaseToken=9 forekomster; host_pin_releasing=1 forekomst)
      ankartier A (T-forekomster 0,0,0,0)
      referenser fran inkluderade targets: tests/cmake/RuntimeTests.cmake
      genererad CMake-metadata: tests/infernix_image_host_pin_lease_facade_test.vcxproj
      storlek 15564 bytes, 305 rader, SHA-256 3d69bd05f06d3076
      ingen T-motsvarighet (varken tests/runtime/test_image_host_pin_lease_facade.cpp eller tests/runtime/test_image_device_lease_facade.cpp for denna filens del finns i taggen), filen ar skapad av grenen: raden far sta som ours-only utan bucket (matt med `git ls-tree -r --name-only windows-2026.12.11 -- <path>`)

    file: tests/models/qwen_image/test_image_host_cache_accounting.cpp
    category: ours-only
    hunks: 1
    anchors: HostCacheAccounting, alloc_for_test, reset_host_cache_accounting
    does: kallfil for blockcache:rakningen; modell qwen_image. Fyra rader over PinnedBytes::alloc_for_test:
      allt pinad ar complete, ett pageable-objekt gor den ofullstandig, ett misslyckat pin gor den
      ofullstandig, och nollstallningen aterstar samtliga tal. Rakningen ar den enda yta dar ett bildjobb
      kan saga om dess DiT-block-cache lag i page-lockad RAM eller i pageable, vilket ar skillnaden mellan
      en 40 s och en 200 s blockloop pa det levererade kortet. Raderna checker med filens egen check()-rakare
      och avslutar med 1 vid fel, inte med assert: bygget ar Release med NDEBUG, dar assert() ar en borta-operation
      som alltid gar igenom, och den versionen rapporterade "Passed" pa inget alls (granskningen 2026-12-28).
      R: absent, T: absent, F: absent; ankaret matt i arbetstradet (HostCacheAccounting=5 forekomster; alloc_for_test=8 forekomster; reset_host_cache_accounting=6 forekomster)
      ankartier A (T-forekomster 0,0,0)
      referenser fran inkluderade targets: tests/models/qwen_image/tests.cmake
      genererad CMake-metadata: tests/infernix_image_host_cache_accounting_test.vcxproj
      storlek 5878 bytes, 121 rader, SHA-256 40315e2f5e1f8a67
      ingen T-motsvarighet (test_image_host_cache_accounting.cpp finns inte i taggen), filen ar skapad av grenen: raden far sta som ours-only utan bucket (matt med `git ls-tree -r --name-only windows-2026.12.11 -- <path>`)

    file: tests/models/qwen4_exp/test_image_interlude_op_real.cpp
    category: ours-only
    hunks: 1
    anchors: infernix_qwen4_exp_image_interlude_op_real_test, device_free_bytes, from_bf16
    does: kallfil for test_image_interlude_op_real.cpp; familj qwen4_exp
      R: present, T: absent, F: absent; ankaret matt i git show R:tests/models/qwen4_exp/test_image_interlude_op_real.cpp (infernix_qwen4_exp_image_interlude_op_real_test=1 forekomster; device_free_bytes=5 forekomster; from_bf16=4 forekomster)
      ankartier A/B (T-forekomster 0,0,3, R-spridning 4,22,25)
      referenser fran inkluderade targets: tests/models/qwen4_exp/image_lane_tests.cmake
      ovriga referenser fran R: docs/maintainer/image-lane.copy-set.json, tests/models/qwen4_exp/test_image_interlude_dit_real.cpp
      genererad CMake-metadata: tests/infernix_qwen4_exp_image_interlude_op_real_test.vcxproj
      storlek 14835 bytes, 279 rader, SHA-256 bef15248b181eec0
      ingen T-motsvarighet (varken tests/models/qwen4_exp/test_image_interlude_op_real.cpp eller tests/models/qwen4/test_image_interlude_op_real.cpp finns i taggen), filen ar skapad av grenen: raden far sta som ours-only utan bucket (matt med `git ls-tree -r --name-only windows-2026.12.11 -- <path>`)

    file: tests/models/qwen4_exp/test_image_interlude_prod_real.cu
    category: ours-only
    hunks: 1
    anchors: infernix_qwen4_exp_image_interlude_prod_real_test, device_free_bytes, floats_of, from_bf16
    does: CUDA-kalla for test_image_interlude_prod_real.cu; familj qwen4_exp
      R: present, T: absent, F: absent; ankaret matt i git show R:tests/models/qwen4_exp/test_image_interlude_prod_real.cu (infernix_qwen4_exp_image_interlude_prod_real_test=1 forekomster; device_free_bytes=8 forekomster; floats_of=2 forekomster; from_bf16=3 forekomster)
      ankartier A/B (T-forekomster 0,0,0,3, R-spridning 8,22,1,25)
      referenser fran inkluderade targets: tests/models/qwen4_exp/image_lane_tests.cmake
      ovriga referenser fran R: docs/maintainer/image-lane.copy-set.json, docs/maintainer/qwen-image-2-1-variables.md, docs/superpowers/plans/2026-10-21-image-memory-admission.md, tests/models/qwen_image/test_image_stream_device_real.cpp
      genererad CMake-metadata: tests/infernix_qwen4_exp_image_interlude_prod_real_test.vcxproj
      storlek 23544 bytes, 404 rader, SHA-256 5bc7b484d021da9a
      ingen T-motsvarighet (varken tests/models/qwen4_exp/test_image_interlude_prod_real.cu eller tests/models/qwen4/test_image_interlude_prod_real.cu finns i taggen), filen ar skapad av grenen: raden far sta som ours-only utan bucket (matt med `git ls-tree -r --name-only windows-2026.12.11 -- <path>`)

    file: tests/models/qwen4_exp/test_image_queue_deadline_real.cu
    category: ours-only
    hunks: 1
    anchors: infernix_qwen4_exp_image_queue_deadline_real_test, check_llm_healthy, start_llm_run, wait_for_door
    does: CUDA-kalla for test_image_queue_deadline_real.cu; familj qwen4_exp
      R: present, T: absent, F: absent; ankaret matt i git show R:tests/models/qwen4_exp/test_image_queue_deadline_real.cu (infernix_qwen4_exp_image_queue_deadline_real_test=1 forekomster; check_llm_healthy=3 forekomster; start_llm_run=3 forekomster; wait_for_door=3 forekomster)
      ankartier A (T-forekomster 0,0,0,0, R-spridning 8,2,2,1)
      referenser fran inkluderade targets: tests/models/qwen4_exp/image_lane_tests.cmake
      ovriga referenser fran R: docs/maintainer/image-lane.copy-set.json
      genererad CMake-metadata: tests/infernix_qwen4_exp_image_queue_deadline_real_test.vcxproj
      storlek 12076 bytes, 258 rader, SHA-256 ecbd51618bf2bb76
      ingen T-motsvarighet (varken tests/models/qwen4_exp/test_image_queue_deadline_real.cu eller tests/models/qwen4/test_image_queue_deadline_real.cu finns i taggen), filen ar skapad av grenen: raden far sta som ours-only utan bucket (matt med `git ls-tree -r --name-only windows-2026.12.11 -- <path>`)

    file: tests/models/qwen4_exp/test_image_yield_real.cpp
    category: ours-only
    hunks: 1
    anchors: infernix_qwen4_exp_image_yield_real_test, device_free_bytes
    does: kallfil for test_image_yield_real.cpp; familj qwen4_exp
      R: present, T: absent, F: absent; ankaret matt i git show R:tests/models/qwen4_exp/test_image_yield_real.cpp (infernix_qwen4_exp_image_yield_real_test=1 forekomster; device_free_bytes=4 forekomster)
      ankartier A (T-forekomster 0,0, R-spridning 5,22)
      referenser fran inkluderade targets: tests/models/qwen4_exp/image_lane_tests.cmake
      ovriga referenser fran R: docs/maintainer/image-lane.copy-set.json, tests/models/qwen4_exp/test_image_interlude_op_real.cpp
      genererad CMake-metadata: tests/infernix_qwen4_exp_image_yield_real_test.vcxproj
      storlek 8483 bytes, 152 rader, SHA-256 bddda43c869b0b6d
      ingen T-motsvarighet (varken tests/models/qwen4_exp/test_image_yield_real.cpp eller tests/models/qwen4/test_image_yield_real.cpp finns i taggen), filen ar skapad av grenen: raden far sta som ours-only utan bucket (matt med `git ls-tree -r --name-only windows-2026.12.11 -- <path>`)



    file: tests/models/qwen4_exp/test_score_real.cpp
    bucket: HISTORY_UNRESOLVED
    category: ours-only
    hunks: 1
    anchors: infernix_qwen4_exp_forward_real_test, partial_sort, read_ids
    does: kallfil for test_score_real.cpp; familj qwen4_exp
      R: present, T: absent, F: absent; ankaret matt i git show R:tests/models/qwen4_exp/test_score_real.cpp (infernix_qwen4_exp_forward_real_test=1 forekomster; partial_sort=1 forekomster; read_ids=2 forekomster)
      ankartier A/B (T-forekomster 0,12,4, R-spridning 8,7,4)
      referenser fran inkluderade targets: tests/models/qwen4_exp/tests.cmake
      genererad CMake-metadata: tests/infernix_qwen4_exp_score_real_test.vcxproj, tests/infernix_qwen4_score_real_test.vcxproj
      storlek 7310 bytes, 135 rader, SHA-256 faba6356cfe68dde
      bucket HISTORY_UNRESOLVED (matt): filen finns inte pa F, och taggen har tests/models/qwen4/test_score_real.cpp, tillagd av uppstroms commit 817f4395b (matt: `git log --format=%h --diff-filter=A -1 windows-2026.12.11 -- tests/models/qwen4/test_score_real.cpp`)

## Familj: image_models (65 filer)

    file: apps/image/main.cpp
    category: ours-only
    hunks: 1
    anchors: fp8_e4m3fn_row_bf16
    does: kallfil for main.cpp; familj image_models
      R: present, T: absent, F: absent; ankaret matt i git show R:apps/image/main.cpp (fp8_e4m3fn_row_bf16=1 forekomster)
      ankartier B (T-forekomster 44, R-spridning 47)
      referenser fran inkluderade targets: apps/CMakeLists.txt, cmake/GenerateBuildId.cmake, src/serve/CMakeLists.txt, tests/ops/tests.cmake
      ovriga referenser fran R: bench/README.md, docs/maintainer/image-integration-points.md, docs/research/2026-11-24-image-edit-port-assessment.md, docs/research/2026-11-24-image-port-cheap-wins.md, docs/superpowers/plans/2026-10-21-image-heartbeat-progress.md
      genererad CMake-metadata: apps/infernix-certify.vcxproj, apps/infernix-launcher.vcxproj, apps/infernix-perplexity.vcxproj, apps/infernix-serve.vcxproj
      storlek 1896 bytes, 53 rader, SHA-256 94f75e88825a0525

    file: bench/image/benchmarks.cmake
    category: ours-only
    hunks: 1
    anchors: infernix_image_stage_bench
    does: byggregistrering for benchmarks.cmake; familj image_models
      R: present, T: absent, F: absent; ankaret matt i git show R:bench/image/benchmarks.cmake (infernix_image_stage_bench=5 forekomster)
      ankartier A (T-forekomster 0, R-spridning 9)
      referenser fran inkluderade targets: bench/CMakeLists.txt
      ovriga referenser fran R: docs/maintainer/image-lane.copy-set.json, docs/maintainer/qwen3_8-flash-next-design.md
      genererad CMake-metadata: ZERO_CHECK.vcxproj, bench/infernix_add_bias_bench.vcxproj, bench/infernix_argmax_bench.vcxproj, bench/infernix_attn_input_proj_bench.vcxproj
      storlek 1184 bytes, 16 rader, SHA-256 5ec9bd47b731f69f

    file: bench/image/image_stage_bench.cpp
    category: ours-only
    hunks: 1
    anchors: image_stage_bench, ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789, chrono_literals, TimingExecutor
    does: kallfil for image_stage_bench.cpp; familj image_models
      R: present, T: absent, F: absent; ankaret matt i git show R:bench/image/image_stage_bench.cpp (image_stage_bench=2 forekomster; ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789=1 forekomster; chrono_literals=1 forekomster; TimingExecutor=4 forekomster)
      ankartier A/B (T-forekomster 0,7,3,0, R-spridning 12,6,3,1)
      referenser fran inkluderade targets: bench/image/benchmarks.cmake
      ovriga referenser fran R: docs/maintainer/image-lane.copy-set.json, docs/superpowers/plans/2026-11-14-image-family-plugin.md, docs/superpowers/specs/2026-10-22-image-timing-design.md
      genererad CMake-metadata: bench/infernix_image_stage_bench.vcxproj
      storlek 17453 bytes, 334 rader, SHA-256 873f8f40929a4347

    file: include/infernix/image/family.h
    category: ours-only
    hunks: 1
    anchors: image_family_names_for_help, parse_image_family, FamilyInitOptions, image_family_for
    does: header for family.h; familj image_models
      R: present, T: absent, F: absent; ankaret matt i git show R:include/infernix/image/family.h (image_family_names_for_help=2 forekomster; parse_image_family=2 forekomster; FamilyInitOptions=2 forekomster; image_family_for=2 forekomster)
      ankartier A (T-forekomster 0,0,0,0, R-spridning 5,7,4,6)
      referenser fran inkluderade targets: plugins/image/CMakeLists.txt, src/serve/image_lane.sources.cmake, tests/cmake/InfernixTests.cmake, tests/cmake/image_lane_tests.cmake
      ovriga referenser fran R: bench/image/image_stage_bench.cpp, docs/maintainer/image-integration-points.md, docs/maintainer/image-lane.copy-set.json, docs/superpowers/plans/2026-11-14-image-family-plugin.md, docs/superpowers/specs/2026-11-14-image-family-plugin-design.md
      storlek 13622 bytes, 221 rader, SHA-256 602210e49659a9ce

    file: include/infernix/image/family_facts.h
    category: ours-only
    hunks: 1
    anchors: DiTDims, VaeTopology, VisionLaneDims, ResidentLedger, VaeStage, VisionDims, ConditionedVision
    does: header for family_facts.h; familj image_models. Seamens egna vardetyper (std-only), namespace infernix::image; de fyra models-headrarna (artifact_constants.h, image_weights.h, image_device_need.h, text_tower.h) inkluderar den och har sina definitioner borttagna
      R: present, T: absent, F: absent; ankaret matt i git show R:include/infernix/image/family_facts.h (DiTDims=1 forekomster; VaeTopology=2 forekomster; VisionLaneDims=1 forekomster; ResidentLedger=1 forekomster; VaeStage=4 forekomster; VisionDims=1 forekomster; ConditionedVision=1 forekomster)
      ankartier B (T-forekomster 0,0,0,0,0,0,0, R-spridning 1,2,1,1,4,1,1)
      referenser fran inkluderade targets: inga i CMake (96 CMake-filer i R sokta pa filnamn och sokvag)
      ovriga referenser fran R: docs/maintainer/image-lane.copy-set.json, include/infernix/image/job_types.h, include/infernix/image/text_tower.h, src/models/qwen_image/artifact_constants.h, src/models/qwen_image/image_device_need.h, src/models/qwen_image/image_weights.h, src/models/qwen_image/text_tower.h
      storlek 17476 bytes, 238 rader, SHA-256 04bfdf922c160597

    file: include/infernix/image/job_helpers.h
    category: ours-only
    hunks: 1
    anchors: rgba_from_generated_channels, image_job_percent, advance_image_job_progress, append_reference_image_planes
    does: header for job_helpers.h; familj image_models. Familjeneutral halv: enhet-till-procent och referensloopen over seamens egna records; qi-derivaten (ImageJobProgressAdapterFor, append_reference_block(s)) lever nu i plugins/image/families/qwen_image_job_helpers.h
      R: present, T: absent, F: absent; ankaret matt i git show R:include/infernix/image/job_helpers.h (rgba_from_generated_channels=1 forekomster; image_job_percent=2 forekomster; advance_image_job_progress=1 forekomster; append_reference_image_planes=1 forekomster)
      ankartier A/B (T-forekomster 0,0,0,0, R-spridning 1,2,1,1)
      referenser fran inkluderade targets: inga i CMake (96 CMake-filer i R sokta pa filnamn och sokvag)
      ovriga referenser fran R: docs/maintainer/image-lane.copy-set.json, docs/research/2026-11-29-image-lane-open-defects.md, include/infernix/image/job_progress.h, plugins/image/families/qwen_image_2_1.cpp, plugins/image/families/qwen_image_job_helpers.h, src/models/qwen_image/image_device_need.h
      storlek 5869 bytes, 95 rader, SHA-256 48c99d8f9545b09b

    file: include/infernix/image/job_progress.h
    category: ours-only
    hunks: 1
    anchors: memory_order_relaxed, ImageJobProgress
    does: header for job_progress.h; familj image_models
      R: present, T: absent, F: absent; ankaret matt i git show R:include/infernix/image/job_progress.h (memory_order_relaxed=5 forekomster; ImageJobProgress=1 forekomster)
      ankartier A/B (T-forekomster 52,0, R-spridning 31,33)
      referenser fran inkluderade targets: inga i CMake (96 CMake-filer i R sokta pa filnamn och sokvag)
      ovriga referenser fran R: bench/image/image_stage_bench.cpp, docs/maintainer/image-integration-points.md, docs/maintainer/image-lane.copy-set.json, docs/superpowers/plans/2026-10-21-image-heartbeat-progress.md, include/infernix/image/job_helpers.h
      storlek 3019 bytes, 57 rader, SHA-256 d648c9ac0f226ece

    file: include/infernix/image/job_types.h
    category: ours-only
    hunks: 1
    anchors: negative_prompt_image_pad_mask, ReferenceVisionPlane, FamilyArtifactFacts, PreparedJobRequest
    does: header for job_types.h; familj image_models
      R: present, T: absent, F: absent; ankaret matt i git show R:include/infernix/image/job_types.h (negative_prompt_image_pad_mask=2 forekomster; ReferenceVisionPlane=2 forekomster; FamilyArtifactFacts=1 forekomster; PreparedJobRequest=2 forekomster)
      ankartier A (T-forekomster 0,0,0,0, R-spridning 6,6,5,8)
      referenser fran inkluderade targets: inga i CMake (96 CMake-filer i R sokta pa filnamn och sokvag)
      ovriga referenser fran R: docs/maintainer/image-lane.copy-set.json, include/infernix/image/family.h, include/infernix/image/family_facts.h, include/infernix/image/job_helpers.h, include/infernix/image/job_progress.h, include/infernix/image/text_tower.h
      storlek 11631 bytes, 208 rader, SHA-256 f4da64c3db672a3e

    file: include/infernix/image/text_tower.h
    category: ours-only
    hunks: 1
    anchors: text_tower, make_tower_conditioned_embeds_provider, ConditionedPromptEmbeds, VisionPatchGeometry
    does: header for text_tower.h; familj image_models
      R: present, T: absent, F: absent; ankaret matt i git show R:include/infernix/image/text_tower.h (text_tower=1 forekomster; make_tower_conditioned_embeds_provider=1 forekomster; ConditionedPromptEmbeds=2 forekomster; VisionPatchGeometry=2 forekomster)
      ankartier A (T-forekomster 0,0,0,0, R-spridning 1,4,3,3)
      referenser fran inkluderade targets: tests/models/qwen_image/tests.cmake
      ovriga referenser fran R: docs/maintainer/image-integration-points.md, docs/maintainer/image-lane.copy-set.json, docs/research/2026-11-24-image-port-cheap-wins.md, docs/superpowers/plans/2026-10-21-image-memory-admission.md, docs/superpowers/specs/2026-10-31-image-edit-multi-reference-design.md
      storlek 7607 bytes, 116 rader, SHA-256 eaf63dbe812264d4

    file: include/infernix/ops/attn_dit_joint.h
    category: ours-only
    hunks: 1
    anchors: attn_dit_joint, attn_dit_joint_block_causal
    does: header for attn_dit_joint.h; familj image_models
      R: present, T: absent, F: absent; ankaret matt i git show R:include/infernix/ops/attn_dit_joint.h (attn_dit_joint=2 forekomster; attn_dit_joint_block_causal=1 forekomster)
      ankartier A (T-forekomster 0,0, R-spridning 32,4)
      referenser fran inkluderade targets: inga i CMake (96 CMake-filer i R sokta pa filnamn och sokvag)
      ovriga referenser fran R: docs/maintainer/image-lane.copy-set.json, docs/research/2026-11-14-image-plugin-grok-review-verified.md, docs/superpowers/specs/2026-10-31-image-edit-prompt-admission-design.md, docs/superpowers/specs/2026-11-14-image-family-plugin-design.md, src/models/qwen_image/dit_block.cpp
      storlek 3820 bytes, 67 rader, SHA-256 ca020b9f13b2e0ae

    file: include/infernix/ops/dit_adaln.h
    category: ours-only
    hunks: 1
    anchors: adaln_gate_add_masked
    does: header for dit_adaln.h; familj image_models
      R: present, T: absent, F: absent; ankaret matt i git show R:include/infernix/ops/dit_adaln.h (adaln_gate_add_masked=1 forekomster)
      ankartier A (T-forekomster 0, R-spridning 4)
      referenser fran inkluderade targets: inga i CMake (96 CMake-filer i R sokta pa filnamn och sokvag)
      ovriga referenser fran R: docs/maintainer/image-lane.copy-set.json, src/models/qwen_image/dit_block.cpp, src/models/qwen_image/image_pipeline.cu, src/ops/dit_adaln/dit_adaln.cpp, tests/models/qwen4_exp/test_image_interlude_dit_real.cpp
      storlek 4523 bytes, 101 rader, SHA-256 edb185fa65521289

    file: include/infernix/ops/image_joint_limits.h
    category: ours-only
    hunks: 1
    anchors: image_joint_range_message
    does: header for image_joint_limits.h; familj image_models
      R: present, T: absent, F: absent; ankaret matt i git show R:include/infernix/ops/image_joint_limits.h (image_joint_range_message=1 forekomster)
      ankartier A (T-forekomster 0, R-spridning 6)
      referenser fran inkluderade targets: inga i CMake (96 CMake-filer i R sokta pa filnamn och sokvag)
      ovriga referenser fran R: docs/maintainer/image-lane.copy-set.json, docs/maintainer/qwen-image-2-1-variables.md, docs/superpowers/specs/2026-11-14-image-family-plugin-design.md, include/infernix/image/family.h, include/infernix/ops/attn_dit_joint.h
      storlek 964 bytes, 24 rader, SHA-256 d113121570ca459a

    file: include/infernix/ops/vae_decoder.h
    category: ours-only
    hunks: 1
    anchors: upsample_nearest_2x
    does: header for vae_decoder.h; familj image_models
      R: present, T: absent, F: absent; ankaret matt i git show R:include/infernix/ops/vae_decoder.h (upsample_nearest_2x=1 forekomster)
      ankartier A (T-forekomster 0, R-spridning 7)
      referenser fran inkluderade targets: inga i CMake (96 CMake-filer i R sokta pa filnamn och sokvag)
      ovriga referenser fran R: docs/maintainer/image-lane.copy-set.json, src/models/qwen_image/image_pipeline.cu, src/ops/vae_decoder/vae_decoder.cpp, tests/models/qwen4_exp/test_image_interlude_dit_real.cu, tests/models/qwen_image/test_image_pipeline_prod_cuda.cu
      storlek 6728 bytes, 131 rader, SHA-256 c435a2e47ec1465e

    file: plugins/image/CMakeLists.txt
    category: ours-only
    hunks: 1
    anchors: infernix_image_plugin
    does: byggregistrering for CMakeLists.txt; familj image_models
      R: present, T: absent, F: absent; ankaret matt i git show R:plugins/image/CMakeLists.txt (infernix_image_plugin=4 forekomster)
      ankartier A (T-forekomster 0, R-spridning 8)
      referenser fran inkluderade targets: cmake/FindFFMPEG.cmake, cmake/GenerateBuildId.cmake, plugins/image/CMakeLists.txt, src/serve/image_lane.sources.cmake, tests/cmake/InfernixTests.cmake, tests/models/qwen_image/tests.cmake
      ovriga referenser fran R: bench/README.md, docs/maintainer/build-system.md, docs/maintainer/image-integration-points.md, docs/maintainer/image-lane.copy-set.json, docs/research/2026-11-14-image-plugin-grok-review-verified.md
      genererad CMake-metadata: ALL_BUILD.vcxproj, ZERO_CHECK.vcxproj, apps/infernix-certify.vcxproj, apps/infernix-launcher.vcxproj
      storlek 3597 bytes, 44 rader, SHA-256 1b97385e0d8438c1

    file: plugins/image/families/qwen_image_2_1.cpp
    category: ours-only
    hunks: 1
    anchors: qwen_image_2_1, qwen_image_2_1_family, make_tower_conditioned_embeds_provider, family_constants_for
    does: kallfil for qwen_image_2_1.cpp; familj image_models
      R: present, T: absent, F: absent; ankaret matt i git show R:plugins/image/families/qwen_image_2_1.cpp (qwen_image_2_1=12 forekomster; qwen_image_2_1_family=3 forekomster; make_tower_conditioned_embeds_provider=1 forekomster; family_constants_for=1 forekomster)
      ankartier A (T-forekomster 0,0,0,0, R-spridning 24,14,4,3)
      referenser fran inkluderade targets: plugins/image/CMakeLists.txt
      ovriga referenser fran R: docs/maintainer/image-integration-points.md, docs/maintainer/image-lane.copy-set.json, docs/maintainer/qwen-image-2-1-variables.md, docs/research/2026-11-29-image-lane-open-defects.md, docs/superpowers/plans/2026-11-14-image-family-plugin.md
      genererad CMake-metadata: plugins/image/infernix_image_plugin.vcxproj
      storlek 56068 bytes, 936 rader, SHA-256 02a31e08c55bb9d6

    file: plugins/image/families/qwen_image_2_1.h
    category: ours-only
    hunks: 1
    anchors: qwen_image_2_1, qwen_image_2_1_family
    does: header for qwen_image_2_1.h; familj image_models
      R: present, T: absent, F: absent; ankaret matt i git show R:plugins/image/families/qwen_image_2_1.h (qwen_image_2_1=1 forekomster; qwen_image_2_1_family=1 forekomster)
      ankartier A (T-forekomster 0,0, R-spridning 24,14)
      referenser fran inkluderade targets: inga i CMake (96 CMake-filer i R sokta pa filnamn och sokvag)
      ovriga referenser fran R: docs/maintainer/image-integration-points.md, docs/maintainer/image-lane.copy-set.json, docs/superpowers/plans/2026-11-14-image-family-plugin.md, docs/superpowers/specs/2026-11-14-image-family-plugin-design.md, plugins/image/families/qwen_image_2_1.cpp
      storlek 906 bytes, 18 rader, SHA-256 8f6d70adb2460593

    file: plugins/image/families/qwen_image_job_helpers.h
    category: ours-only
    hunks: 1
    anchors: ImageJobProgressAdapterFor, append_reference_blocks, append_reference_block
    does: header for qwen_image_job_helpers.h; familj image_models. Familjens halv av job-hjalparna: qi-derivaten av seamens familjeneutrala job_helpers.h (progress-vyn fran ett jobbposter, encoding av ett plan med familjens VAE); inkluderar models ar tillatet har, inte i include/
      R: present, T: absent, F: absent; ankaret matt i git show R:plugins/image/families/qwen_image_job_helpers.h (ImageJobProgressAdapterFor=3 forekomster; append_reference_blocks=1 forekomster; append_reference_block=2 forekomster)
      ankartier A/B (T-forekomster 0,0,0, R-spridning 3,1,2)
      referenser fran inkluderade targets: inga i CMake (96 CMake-filer i R sokta pa filnamn och sokvag)
      ovriga referenser fran R: docs/maintainer/image-lane.copy-set.json, plugins/image/families/qwen_image_2_1.cpp
      storlek 4910 bytes, 95 rader, SHA-256 77b67877a3345a01

    file: plugins/image/serve/chat_image_tool.h
    category: ours-only
    hunks: 1
    anchors: chat_image_tool, chat_image_attempts_for_response, ChatImageToolRound, ChatImageAttempt
    does: header for chat_image_tool.h; familj image_models
      R: present, T: absent, F: absent; ankaret matt i git show R:plugins/image/serve/chat_image_tool.h (chat_image_tool=4 forekomster; chat_image_attempts_for_response=1 forekomster; ChatImageToolRound=2 forekomster; ChatImageAttempt=4 forekomster)
      ankartier A (T-forekomster 0,0,0,0, R-spridning 46,5,3,2)
      referenser fran inkluderade targets: plugins/image/CMakeLists.txt
      ovriga referenser fran R: docs/maintainer/image-integration-points.md, docs/maintainer/image-lane.copy-set.json, docs/maintainer/qwen-image-2-1-variables.md, docs/research/2026-11-24-image-port-cheap-wins.md, docs/superpowers/plans/2026-10-21-image-memory-admission.md
      storlek 14641 bytes, 211 rader, SHA-256 efd849f91db4df7c

    file: plugins/image/serve/image_module.h
    category: ours-only
    hunks: 1
    anchors: image_module, image_generation_not_configured, ImageGenerationService, ImageJobProgress
    does: header for image_module.h; familj image_models
      R: present, T: absent, F: absent; ankaret matt i git show R:plugins/image/serve/image_module.h (image_module=4 forekomster; image_generation_not_configured=3 forekomster; ImageGenerationService=3 forekomster; ImageJobProgress=2 forekomster)
      ankartier A (T-forekomster 0,0,0,0, R-spridning 25,17,24,33)
      referenser fran inkluderade targets: plugins/image/CMakeLists.txt, src/serve/CMakeLists.txt
      ovriga referenser fran R: docs/maintainer/image-integration-points.md, docs/maintainer/image-lane.copy-set.json, docs/superpowers/plans/2026-11-14-image-family-plugin.md, plugins/image/serve/image_module.cpp, src/serve/anthropic_messages_http.cpp
      storlek 16342 bytes, 229 rader, SHA-256 350d5a8c014c6170

    file: src/media/encode/png_encode.cpp
    category: ours-only
    hunks: 1
    anchors: png_encode, INFERNIX_MEDIA_ZLIB_ENCODER, append_filtered_row, append_stored_zlib
    does: kallfil for png_encode.cpp; familj image_models
      R: present, T: absent, F: absent; ankaret matt i git show R:src/media/encode/png_encode.cpp (png_encode=2 forekomster; INFERNIX_MEDIA_ZLIB_ENCODER=2 forekomster; append_filtered_row=2 forekomster; append_stored_zlib=2 forekomster)
      ankartier A (T-forekomster 0,0,0,0, R-spridning 8,4,1,1)
      referenser fran inkluderade targets: src/media/CMakeLists.txt
      ovriga referenser fran R: docs/maintainer/image-lane.copy-set.json
      genererad CMake-metadata: src/media/infernix_media_encode.vcxproj
      storlek 10116 bytes, 210 rader, SHA-256 6fc35a7bafd9b272

    file: src/media/encode/png_encode.h
    category: ours-only
    hunks: 1
    anchors: INFERNIX_MEDIA_ZLIB_ENCODER
    does: header for png_encode.h; familj image_models
      R: present, T: absent, F: absent; ankaret matt i git show R:src/media/encode/png_encode.h (INFERNIX_MEDIA_ZLIB_ENCODER=1 forekomster)
      ankartier A (T-forekomster 0, R-spridning 4)
      referenser fran inkluderade targets: inga i CMake (96 CMake-filer i R sokta pa filnamn och sokvag)
      ovriga referenser fran R: docs/maintainer/image-lane.copy-set.json, src/media/encode/png_encode.cpp, src/serve/image_generation_service.cpp, tests/test_image_device_need.cpp, tests/test_image_generation_service.cpp
      storlek 1059 bytes, 21 rader, SHA-256 3403bf015d36ae94

    file: src/models/qwen_image/artifact_constants.cpp
    category: ours-only
    hunks: 1
    anchors: artifact_constants, INFERNIX_IMAGE_READS_ARTIFACT_CONSTANTS, qwen_image, vae_finite_number_array_of
    does: kallfil for artifact_constants.cpp; familj image_models
      R: present, T: absent, F: absent; ankaret matt i git show R:src/models/qwen_image/artifact_constants.cpp (artifact_constants=2 forekomster; INFERNIX_IMAGE_READS_ARTIFACT_CONSTANTS=2 forekomster; qwen_image=6 forekomster; vae_finite_number_array_of=3 forekomster)
      ankartier A (T-forekomster 0,0,0,0, R-spridning 21,4,137,1)
      referenser fran inkluderade targets: src/models/qwen_image/sources.cmake, tests/models/qwen_image/tests.cmake
      ovriga referenser fran R: docs/maintainer/image-lane.copy-set.json, docs/maintainer/qwen-image-2-1-variables.md, src/models/qwen_image/rope.h, tests/models/qwen_image/scheduler_constants_fixture.h, tests/models/qwen_image/test_image_pipeline_prod_cuda.cu
      genererad CMake-metadata: src/models/infernix_qwen_image.vcxproj, tests/infernix_image_artifact_constants_test.vcxproj
      storlek 55113 bytes, 882 rader, SHA-256 d285f4424d5b061d

    file: src/models/qwen_image/artifact_constants.h
    category: ours-only
    hunks: 1
    anchors: INFERNIX_IMAGE_READS_ARTIFACT_CONSTANTS, qwen_image, SchedulerConstants, DitRopeAxes
    does: header for artifact_constants.h; familj image_models
      R: present, T: absent, F: absent; ankaret matt i git show R:src/models/qwen_image/artifact_constants.h (INFERNIX_IMAGE_READS_ARTIFACT_CONSTANTS=4 forekomster; qwen_image=8 forekomster; SchedulerConstants=2 forekomster; DitRopeAxes=2 forekomster)
      ankartier A (T-forekomster 0,0,0,0, R-spridning 4,137,13,12)
      referenser fran inkluderade targets: src/models/qwen_image/sources.cmake, tests/models/qwen_image/tests.cmake
      ovriga referenser fran R: docs/maintainer/image-lane.copy-set.json, docs/maintainer/qwen-image-2-1-variables.md, src/models/qwen_image/artifact_constants.cpp, src/models/qwen_image/image_device_need.h, src/models/qwen_image/image_weights.cpp
      storlek 18265 bytes, 249 rader, SHA-256 c74ca1841bcf5430

    file: src/models/qwen_image/dit_block.cpp
    category: ours-only
    hunks: 1
    anchors: dit_block, qwen_image, attn_dit_joint_block_causal, run_block
    does: kallfil for dit_block.cpp; familj image_models
      R: present, T: absent, F: absent; ankaret matt i git show R:src/models/qwen_image/dit_block.cpp (dit_block=1 forekomster; qwen_image=3 forekomster; attn_dit_joint_block_causal=1 forekomster; run_block=1 forekomster)
      ankartier A/B (T-forekomster 0,0,0,1, R-spridning 10,137,4,10)
      referenser fran inkluderade targets: src/models/qwen_image/sources.cmake
      ovriga referenser fran R: docs/maintainer/image-lane.copy-set.json, docs/maintainer/qwen-image-2-1-variables.md, docs/research/2026-11-24-image-edit-port-assessment.md, src/models/qwen_image/image_device_need.h, src/models/qwen_image/image_pipeline.cu
      genererad CMake-metadata: src/models/infernix_qwen_image_runtime.vcxproj
      storlek 4322 bytes, 91 rader, SHA-256 55b1d5f99dca51d6

    file: src/models/qwen_image/dit_block.h
    category: ours-only
    hunks: 1
    anchors: qwen_image, infernix_qwen_image, DiTWorkspace
    does: header for dit_block.h; familj image_models
      R: present, T: absent, F: absent; ankaret matt i git show R:src/models/qwen_image/dit_block.h (qwen_image=3 forekomster; infernix_qwen_image=1 forekomster; DiTWorkspace=2 forekomster)
      ankartier A (T-forekomster 0,0,0, R-spridning 137,20,7)
      referenser fran inkluderade targets: inga i CMake (96 CMake-filer i R sokta pa filnamn och sokvag)
      ovriga referenser fran R: docs/maintainer/image-lane.copy-set.json, src/models/qwen_image/dit_block.cpp, src/models/qwen_image/image_pipeline.cu, tests/models/qwen4_exp/test_image_interlude_dit_real.cpp, tests/models/qwen4_exp/test_image_interlude_dit_real.cu
      storlek 2875 bytes, 46 rader, SHA-256 edb2d5800d82a7c0

    file: src/models/qwen_image/embed_gather.cpp
    category: ours-only
    hunks: 1
    anchors: embed_gather, qwen_image, build_inputs_embeds
    does: kallfil for embed_gather.cpp; familj image_models
      R: present, T: absent, F: absent; ankaret matt i git show R:src/models/qwen_image/embed_gather.cpp (embed_gather=1 forekomster; qwen_image=3 forekomster; build_inputs_embeds=4 forekomster)
      ankartier A/B (T-forekomster 10,0,0, R-spridning 17,137,5)
      referenser fran inkluderade targets: src/models/qwen_image/sources.cmake, tests/models/qwen_image/tests.cmake
      ovriga referenser fran R: docs/maintainer/image-lane.copy-set.json
      genererad CMake-metadata: src/models/infernix_qwen_image.vcxproj, tests/infernix_image_embed_gather_test.vcxproj
      storlek 1697 bytes, 41 rader, SHA-256 1c57c7e2a54bab92

    file: src/models/qwen_image/embed_gather.h
    category: ours-only
    hunks: 1
    anchors: embed_gather, qwen_image, build_inputs_embeds
    does: header for embed_gather.h; familj image_models
      R: present, T: absent, F: absent; ankaret matt i git show R:src/models/qwen_image/embed_gather.h (embed_gather=1 forekomster; qwen_image=2 forekomster; build_inputs_embeds=1 forekomster)
      ankartier A/B (T-forekomster 10,0,0, R-spridning 17,137,5)
      referenser fran inkluderade targets: inga i CMake (96 CMake-filer i R sokta pa filnamn och sokvag)
      ovriga referenser fran R: docs/maintainer/image-lane.copy-set.json, eval/corpora/iqs-1/data/code/code-0.txt, eval/corpora/perplexity-1m/data/ninfer/00.txt, eval/corpora/perplexity-1m/provenance/ninfer.jsonl, src/models/qwen_image/embed_gather.cpp
      storlek 1717 bytes, 26 rader, SHA-256 4a017a99aaf3a0b6

    file: src/models/qwen_image/image_device_need.h
    category: ours-only
    hunks: 1
    anchors: image_device_need, qwen_image, expected_dit_max_top_level_object_bytes, require_patches_within_vision_ledger
    does: header for image_device_need.h; familj image_models
      R: present, T: absent, F: absent; ankaret matt i git show R:src/models/qwen_image/image_device_need.h (image_device_need=28 forekomster; qwen_image=20 forekomster; expected_dit_max_top_level_object_bytes=1 forekomster; require_patches_within_vision_ledger=7 forekomster)
      ankartier A (T-forekomster 0,0,0,0, R-spridning 36,137,4,4)
      referenser fran inkluderade targets: inga i CMake (96 CMake-filer i R sokta pa filnamn och sokvag)
      ovriga referenser fran R: docs/maintainer/image-lane.copy-set.json, docs/maintainer/qwen-image-2-1-variables.md, docs/research/2026-11-14-image-plugin-grok-review-verified.md, docs/research/2026-11-29-image-lane-open-defects.md, docs/superpowers/plans/2026-10-21-image-memory-admission.md
      storlek 112883 bytes, 1359 rader, SHA-256 6b8196a47f191f16

    file: src/models/qwen_image/image_device_util.h
    category: ours-only
    hunks: 1
    anchors: image_device_util, qwen_image, test_every_peak_winner_has_a_site, host_cache_alloc_flags
    does: header for image_device_util.h; familj image_models
      R: present, T: absent, F: absent; ankaret matt i git show R:src/models/qwen_image/image_device_util.h (image_device_util=1 forekomster; qwen_image=6 forekomster; test_every_peak_winner_has_a_site=1 forekomster; host_cache_alloc_flags=2 forekomster)
      ankartier A (T-forekomster 0,0,0,0, R-spridning 27,137,3,2)
      referenser fran inkluderade targets: inga i CMake (96 CMake-filer i R sokta pa filnamn och sokvag)
      ovriga referenser fran R: docs/maintainer/image-lane.copy-set.json, docs/research/2026-11-14-image-plugin-grok-review-verified.md, docs/research/2026-11-24-image-edit-port-assessment.md, docs/research/2026-11-29-image-lane-open-defects.md, docs/superpowers/plans/2026-10-21-image-memory-admission.md
      storlek 40963 bytes, 744 rader, SHA-256 af0fbb182a201314

    file: src/models/qwen_image/image_job.h
    category: ours-only
    hunks: 1
    anchors: image_job, qwen_image, read_scheduler_config, ImageGeometry
    does: header for image_job.h; familj image_models
      R: present, T: absent, F: absent; ankaret matt i git show R:src/models/qwen_image/image_job.h (image_job=1 forekomster; qwen_image=3 forekomster; read_scheduler_config=1 forekomster; ImageGeometry=5 forekomster)
      ankartier A (T-forekomster 0,0,0,0, R-spridning 67,137,10,23)
      referenser fran inkluderade targets: inga i CMake (96 CMake-filer i R sokta pa filnamn och sokvag)
      ovriga referenser fran R: docs/maintainer/image-lane.copy-set.json, docs/superpowers/plans/2026-10-21-image-memory-admission.md, plugins/image/families/qwen_image_2_1.cpp, src/models/qwen_image/image_device_need.h, tests/models/qwen4_exp/test_image_interlude_prod_real.cu
      storlek 2766 bytes, 57 rader, SHA-256 1e375ec7ea669213

    file: src/models/qwen_image/image_pipeline.cu
    category: ours-only
    hunks: 1
    anchors: image_pipeline, qwen_image, require_peak_reservation_accounted, predicted_peak_bytes_for
    does: CUDA-kalla for image_pipeline.cu; familj image_models
      R: present, T: absent, F: absent; ankaret matt i git show R:src/models/qwen_image/image_pipeline.cu (image_pipeline=3 forekomster; qwen_image=13 forekomster; require_peak_reservation_accounted=4 forekomster; predicted_peak_bytes_for=2 forekomster)
      ankartier A (T-forekomster 0,0,0,0, R-spridning 60,137,3,8)
      referenser fran inkluderade targets: src/models/qwen_image/sources.cmake
      ovriga referenser fran R: docs/maintainer/image-integration-points.md, docs/maintainer/image-lane.copy-set.json, docs/maintainer/qwen-image-2-1-variables.md, docs/research/2026-11-14-image-plugin-grok-review-verified.md, docs/research/2026-11-24-image-edit-port-assessment.md
      genererad CMake-metadata: src/models/infernix_qwen_image_runtime.vcxproj
      storlek 112241 bytes, 1751 rader, SHA-256 6a66938f829a47df

    file: src/models/qwen_image/image_pipeline.h
    category: ours-only
    hunks: 1
    anchors: image_pipeline, qwen_image, negative_prompt_image_pad_mask, ReferenceEncodeInputs
    does: header for image_pipeline.h; familj image_models
      R: present, T: absent, F: absent; ankaret matt i git show R:src/models/qwen_image/image_pipeline.h (image_pipeline=4 forekomster; qwen_image=10 forekomster; negative_prompt_image_pad_mask=1 forekomster; ReferenceEncodeInputs=2 forekomster)
      ankartier A (T-forekomster 0,0,0,0, R-spridning 60,137,6,7)
      referenser fran inkluderade targets: inga i CMake (96 CMake-filer i R sokta pa filnamn och sokvag)
      ovriga referenser fran R: docs/maintainer/image-lane.copy-set.json, docs/superpowers/plans/2026-10-21-image-heartbeat-progress.md, docs/superpowers/plans/2026-10-21-image-memory-admission.md, docs/superpowers/plans/2026-10-22-image-timing.md, docs/superpowers/plans/2026-11-14-image-family-plugin.md
      storlek 17181 bytes, 228 rader, SHA-256 e3e191da5f3f6347

    file: src/models/qwen_image/image_weights.cpp
    category: ours-only
    hunks: 1
    anchors: image_weights, qwen_image, kQwenImageVaeResnetsPerUpBlock, vae_decoder_max_operand_bytes
    does: kallfil for image_weights.cpp; familj image_models
      R: present, T: absent, F: absent; ankaret matt i git show R:src/models/qwen_image/image_weights.cpp (image_weights=3 forekomster; qwen_image=10 forekomster; kQwenImageVaeResnetsPerUpBlock=2 forekomster; vae_decoder_max_operand_bytes=4 forekomster)
      ankartier A (T-forekomster 0,0,0,0, R-spridning 46,137,3,8)
      referenser fran inkluderade targets: src/models/qwen_image/sources.cmake
      ovriga referenser fran R: docs/maintainer/image-lane.copy-set.json, docs/maintainer/qwen-image-2-1-variables.md, docs/research/2026-11-14-image-plugin-grok-review-verified.md, docs/research/2026-11-24-image-edit-port-assessment.md, docs/research/2026-11-24-image-port-cheap-wins.md
      genererad CMake-metadata: src/models/infernix_qwen_image.vcxproj
      storlek 69586 bytes, 1092 rader, SHA-256 df3bd58e8a7db2a6

    file: src/models/qwen_image/image_weights.h
    category: ours-only
    hunks: 1
    anchors: image_weights, qwen_image, INFERNIX_IMAGE_READS_ARTIFACT_CONSTANTS, VisionMergerWeights
    does: header for image_weights.h; familj image_models
      R: present, T: absent, F: absent; ankaret matt i git show R:src/models/qwen_image/image_weights.h (image_weights=1 forekomster; qwen_image=10 forekomster; INFERNIX_IMAGE_READS_ARTIFACT_CONSTANTS=2 forekomster; VisionMergerWeights=3 forekomster)
      ankartier A (T-forekomster 0,0,0,0, R-spridning 46,137,4,3)
      referenser fran inkluderade targets: inga i CMake (96 CMake-filer i R sokta pa filnamn och sokvag)
      ovriga referenser fran R: docs/maintainer/image-integration-points.md, docs/maintainer/image-lane.copy-set.json, docs/maintainer/qwen-image-2-1-variables.md, docs/research/2026-11-14-image-plugin-grok-review-verified.md, docs/research/2026-11-29-image-lane-open-defects.md
      storlek 28447 bytes, 417 rader, SHA-256 16f6ae791510cd3e

    file: src/models/qwen_image/img_mask.cpp
    category: ours-only
    hunks: 1
    anchors: img_mask, infernix_image_img_mask_test, build_img_mask, qwen_image
    does: kallfil for img_mask.cpp; familj image_models
      R: present, T: absent, F: absent; ankaret matt i git show R:src/models/qwen_image/img_mask.cpp (img_mask=5 forekomster; infernix_image_img_mask_test=1 forekomster; build_img_mask=1 forekomster; qwen_image=3 forekomster)
      ankartier A (T-forekomster 0,0,0,0, R-spridning 12,3,7,137)
      referenser fran inkluderade targets: src/models/qwen_image/sources.cmake, tests/models/qwen_image/tests.cmake
      ovriga referenser fran R: docs/maintainer/image-lane.copy-set.json
      genererad CMake-metadata: src/models/infernix_qwen_image.vcxproj, tests/infernix_image_img_mask_test.vcxproj
      storlek 1418 bytes, 29 rader, SHA-256 7588d438e95f3efa

    file: src/models/qwen_image/img_mask.h
    category: ours-only
    hunks: 1
    anchors: img_mask, qwen_image, image_pad_mask_base
    does: header for img_mask.h; familj image_models
      R: present, T: absent, F: absent; ankaret matt i git show R:src/models/qwen_image/img_mask.h (img_mask=6 forekomster; qwen_image=2 forekomster; image_pad_mask_base=4 forekomster)
      ankartier A (T-forekomster 0,0,0, R-spridning 12,137,7)
      referenser fran inkluderade targets: inga i CMake (96 CMake-filer i R sokta pa filnamn och sokvag)
      ovriga referenser fran R: docs/maintainer/image-lane.copy-set.json, src/models/qwen_image/img_mask.cpp, tests/models/qwen_image/test_image_img_mask.cpp, tests/models/qwen_image/test_image_job_assembly.cpp
      storlek 2065 bytes, 33 rader, SHA-256 7ad39f7e3d349094

    file: src/models/qwen_image/joint_layout.cpp
    category: ours-only
    hunks: 1
    anchors: joint_layout, build_joint_layout, qwen_image, expanded_image_pad_mask
    does: kallfil for joint_layout.cpp; familj image_models
      R: present, T: absent, F: absent; ankaret matt i git show R:src/models/qwen_image/joint_layout.cpp (joint_layout=3 forekomster; build_joint_layout=1 forekomster; qwen_image=4 forekomster; expanded_image_pad_mask=2 forekomster)
      ankartier A (T-forekomster 0,0,0,0, R-spridning 24,16,137,5)
      referenser fran inkluderade targets: src/models/qwen_image/sources.cmake, tests/models/qwen_image/tests.cmake
      ovriga referenser fran R: docs/maintainer/image-lane.copy-set.json, docs/research/2026-11-14-image-plugin-grok-review-verified.md, docs/superpowers/specs/2026-10-31-image-edit-prompt-admission-design.md, src/models/qwen_image/image_pipeline.cu, src/models/qwen_image/rope.cpp
      genererad CMake-metadata: src/models/infernix_qwen_image.vcxproj, tests/infernix_image_joint_layout_test.vcxproj
      storlek 6473 bytes, 144 rader, SHA-256 60ba4838267a5e23

    file: src/models/qwen_image/joint_layout.h
    category: ours-only
    hunks: 1
    anchors: joint_layout, qwen_image, image_generation_service, JointLayout
    does: header for joint_layout.h; familj image_models
      R: present, T: absent, F: absent; ankaret matt i git show R:src/models/qwen_image/joint_layout.h (joint_layout=3 forekomster; qwen_image=3 forekomster; image_generation_service=1 forekomster; JointLayout=2 forekomster)
      ankartier A (T-forekomster 0,0,0,0, R-spridning 24,137,64,6)
      referenser fran inkluderade targets: inga i CMake (96 CMake-filer i R sokta pa filnamn och sokvag)
      ovriga referenser fran R: docs/maintainer/image-lane.copy-set.json, docs/superpowers/specs/2026-10-31-image-edit-operating-point-design.md, docs/superpowers/specs/2026-10-31-image-edit-prompt-admission-design.md, docs/superpowers/specs/2026-10-31-image-edit-qwen21-parity-roadmap.md, plugins/image/families/qwen_image_2_1.cpp
      storlek 6691 bytes, 100 rader, SHA-256 6151e0bed4964151

    file: src/models/qwen_image/noise.cpp
    category: ours-only
    hunks: 1
    anchors: qwen_image, x94D049BB133111EBULL, fill_normal, SplitMix64
    does: kallfil for noise.cpp; familj image_models
      R: present, T: absent, F: absent; ankaret matt i git show R:src/models/qwen_image/noise.cpp (qwen_image=3 forekomster; x94D049BB133111EBULL=1 forekomster; fill_normal=1 forekomster; SplitMix64=4 forekomster)
      ankartier A/B (T-forekomster 0,7,0,0, R-spridning 137,5,11,2)
      referenser fran inkluderade targets: src/models/qwen_image/sources.cmake, tests/models/qwen_image/tests.cmake
      ovriga referenser fran R: docs/maintainer/image-lane.copy-set.json
      genererad CMake-metadata: src/models/infernix_qwen_image.vcxproj, tests/infernix_image_noise_test.vcxproj
      storlek 1778 bytes, 47 rader, SHA-256 06db47d846f1a12e

    file: src/models/qwen_image/noise.h
    category: ours-only
    hunks: 1
    anchors: qwen_image
    does: header for noise.h; familj image_models
      R: present, T: absent, F: absent; ankaret matt i git show R:src/models/qwen_image/noise.h (qwen_image=2 forekomster)
      ankartier A (T-forekomster 0, R-spridning 137)
      referenser fran inkluderade targets: inga i CMake (96 CMake-filer i R sokta pa filnamn och sokvag)
      ovriga referenser fran R: docs/maintainer/image-lane.copy-set.json, docs/superpowers/specs/2026-10-31-image-edit-seed-and-latent-seam-design.md, include/infernix/image/job_types.h, plugins/image/families/qwen_image_2_1.cpp, src/models/qwen_image/noise.cpp
      storlek 933 bytes, 19 rader, SHA-256 a8e73e6774e80b78

    file: src/models/qwen_image/rope.cpp
    category: ours-only
    hunks: 1
    anchors: infernix_image_rope_prod_test, build_joint_rope_blocks, build_joint_rope, emit_rope_rows
    does: kallfil for rope.cpp; familj image_models
      R: present, T: absent, F: absent; ankaret matt i git show R:src/models/qwen_image/rope.cpp (infernix_image_rope_prod_test=1 forekomster; build_joint_rope_blocks=3 forekomster; build_joint_rope=4 forekomster; emit_rope_rows=2 forekomster)
      ankartier A (T-forekomster 0,0,0,0, R-spridning 5,3,12,4)
      referenser fran inkluderade targets: src/models/qwen_image/sources.cmake, src/ops/basic_sources.cmake, src/ops/rmsnorm_rope/sources.cmake, tests/models/qwen3_5/tests.cmake, tests/ops/tests.cmake
      ovriga referenser fran R: docs/maintainer/image-lane.copy-set.json, docs/maintainer/qwen3_8-flash-next-design.md, docs/research/2026-11-14-image-plugin-grok-review-verified.md, docs/superpowers/specs/2026-11-14-image-family-plugin-design.md, src/models/qwen_image/artifact_constants.cpp
      genererad CMake-metadata: src/models/infernix_qwen_image.vcxproj, src/ops/infernix_ops.vcxproj, tests/infernix_ops_elementwise_test.vcxproj, tests/infernix_qwen3_5_text_qk_norm_rope_test.vcxproj
      storlek 4942 bytes, 91 rader, SHA-256 109a7c24d8067de6

    file: src/models/qwen_image/rope.h
    category: ours-only
    hunks: 1
    anchors: infernix_image_rope_prod_test, qwen_image
    does: header for rope.h; familj image_models
      R: present, T: absent, F: absent; ankaret matt i git show R:src/models/qwen_image/rope.h (infernix_image_rope_prod_test=1 forekomster; qwen_image=3 forekomster)
      ankartier A (T-forekomster 0,0, R-spridning 5,137)
      referenser fran inkluderade targets: inga i CMake (96 CMake-filer i R sokta pa filnamn och sokvag)
      ovriga referenser fran R: bench/ops/rmsnorm_rope_bench.cu, bench/ops/rope_bench.cu, docs/maintainer/image-lane.copy-set.json, docs/maintainer/qwen-image-2-1-variables.md, eval/corpora/perplexity-1m/data/ninfer/01.txt
      storlek 6706 bytes, 97 rader, SHA-256 354a22765f822e9e

    file: src/models/qwen_image/scheduler.cpp
    category: ours-only
    hunks: 1
    anchors: qwen_image, num_train_timesteps, calculate_shift, build_schedule
    does: kallfil for scheduler.cpp; familj image_models
      R: present, T: absent, F: absent; ankaret matt i git show R:src/models/qwen_image/scheduler.cpp (qwen_image=3 forekomster; num_train_timesteps=1 forekomster; calculate_shift=1 forekomster; build_schedule=1 forekomster)
      ankartier A/B (T-forekomster 0,0,0,2, R-spridning 137,13,12,12)
      referenser fran inkluderade targets: src/models/qwen_image/sources.cmake, tests/cmake/RuntimeTests.cmake, tests/models/qwen_image/tests.cmake
      ovriga referenser fran R: docs/maintainer/image-integration-points.md, docs/maintainer/image-lane.copy-set.json, docs/superpowers/specs/2026-10-31-image-edit-qwen21-parity-roadmap.md, docs/superpowers/specs/2026-11-14-image-family-plugin-design.md
      genererad CMake-metadata: src/models/infernix_qwen_image.vcxproj, tests/infernix_image_scheduler_test.vcxproj, tests/infernix_scheduler_test.vcxproj
      storlek 2572 bytes, 54 rader, SHA-256 5735a0e83e6da689

    file: src/models/qwen_image/scheduler.h
    category: ours-only
    hunks: 1
    anchors: qwen_image, FlowMatchEulerDiscrete
    does: header for scheduler.h; familj image_models
      R: present, T: absent, F: absent; ankaret matt i git show R:src/models/qwen_image/scheduler.h (qwen_image=4 forekomster; FlowMatchEulerDiscrete=1 forekomster)
      ankartier A (T-forekomster 0,0, R-spridning 137,15)
      referenser fran inkluderade targets: inga i CMake (96 CMake-filer i R sokta pa filnamn och sokvag)
      ovriga referenser fran R: docs/maintainer/engine-architecture.md, docs/maintainer/image-lane.copy-set.json, docs/maintainer/qwen3_8-flash-next-design.md, docs/maintainer/resource-scheduling-and-context-cache.md, docs/research/2026-11-14-image-plugin-grok-review-verified.md
      storlek 2121 bytes, 39 rader, SHA-256 eb4daeab858f1393

    file: src/models/qwen_image/sources.cmake
    category: ours-only
    hunks: 1
    anchors: infernix_qwen_image_runtime, infernix_qwen_image
    does: byggregistrering for sources.cmake; familj image_models
      R: present, T: absent, F: absent; ankaret matt i git show R:src/models/qwen_image/sources.cmake (infernix_qwen_image_runtime=3 forekomster; infernix_qwen_image=7 forekomster)
      ankartier A (T-forekomster 0,0, R-spridning 12,20)
      referenser fran inkluderade targets: plugins/image/CMakeLists.txt, src/models/CMakeLists.txt, src/models/qwen4_exp/program_sources.cmake, src/ops/CMakeLists.txt, src/ops/linear/sources.cmake, src/serve/CMakeLists.txt
      ovriga referenser fran R: docs/maintainer/build-system.md, docs/maintainer/image-integration-points.md, docs/maintainer/image-lane.copy-set.json, docs/maintainer/op-development.md, docs/maintainer/qwen3_8-flash-next-design.md
      genererad CMake-metadata: ZERO_CHECK.vcxproj, src/models/infernix_expert_offload_cache.vcxproj, src/models/infernix_model_loading.vcxproj, src/models/infernix_model_runtime.vcxproj
      storlek 2017 bytes, 32 rader, SHA-256 3d22d35f382d2b20

    file: src/models/qwen_image/text_embeds.cpp
    category: ours-only
    hunks: 1
    anchors: text_embeds, qwen_image, encoder_attention_mask, build_prompt_embeds
    does: kallfil for text_embeds.cpp; familj image_models
      R: present, T: absent, F: absent; ankaret matt i git show R:src/models/qwen_image/text_embeds.cpp (text_embeds=1 forekomster; qwen_image=3 forekomster; encoder_attention_mask=2 forekomster; build_prompt_embeds=1 forekomster)
      ankartier A (T-forekomster 0,0,0,0, R-spridning 9,137,7,11)
      referenser fran inkluderade targets: src/models/qwen_image/sources.cmake, tests/models/qwen_image/tests.cmake
      ovriga referenser fran R: docs/maintainer/image-lane.copy-set.json, tests/models/qwen_image/test_image_embed_gather.cpp
      genererad CMake-metadata: src/models/infernix_qwen_image.vcxproj, tests/infernix_image_text_embeds_test.vcxproj
      storlek 1891 bytes, 45 rader, SHA-256 1afe9d2b35e34f53

    file: src/models/qwen_image/text_embeds.h
    category: ours-only
    hunks: 1
    anchors: qwen_image, infernix_image_texttower_prod_cuda_test, TextEmbeds
    does: header for text_embeds.h; familj image_models
      R: present, T: absent, F: absent; ankaret matt i git show R:src/models/qwen_image/text_embeds.h (qwen_image=2 forekomster; infernix_image_texttower_prod_cuda_test=1 forekomster; TextEmbeds=2 forekomster)
      ankartier A (T-forekomster 0,0,0, R-spridning 137,4,5)
      referenser fran inkluderade targets: inga i CMake (96 CMake-filer i R sokta pa filnamn och sokvag)
      ovriga referenser fran R: docs/maintainer/image-lane.copy-set.json, src/models/qwen_image/text_embeds.cpp, tests/models/qwen_image/test_image_job_assembly.cpp, tests/models/qwen_image/test_image_text_embeds.cpp, tests/models/qwen_image/test_image_texttower_prod_cuda.cu
      storlek 2514 bytes, 41 rader, SHA-256 bfcbfcfb084604ec

    file: src/models/qwen_image/text_tower.cu
    category: ours-only
    hunks: 1
    anchors: text_tower, run_text_tower, qwen_image, ConditionedTextTowerOutput
    does: CUDA-kalla for text_tower.cu; familj image_models
      R: present, T: absent, F: absent; ankaret matt i git show R:src/models/qwen_image/text_tower.cu (text_tower=3 forekomster; run_text_tower=1 forekomster; qwen_image=4 forekomster; ConditionedTextTowerOutput=2 forekomster)
      ankartier A (T-forekomster 0,0,0,0, R-spridning 53,10,137,4)
      referenser fran inkluderade targets: src/models/qwen_image/sources.cmake, tests/models/qwen_image/tests.cmake
      ovriga referenser fran R: docs/maintainer/image-lane.copy-set.json, docs/research/2026-11-14-image-plugin-grok-review-verified.md, docs/research/2026-11-29-image-lane-open-defects.md, docs/superpowers/plans/2026-11-29-image-need-ledger.md, docs/superpowers/specs/2026-10-31-image-edit-mrope-from-config-design.md
      genererad CMake-metadata: src/models/infernix_qwen_image_runtime.vcxproj
      storlek 28942 bytes, 499 rader, SHA-256 99658b45a1cca955

    file: src/models/qwen_image/text_tower.h
    category: ours-only
    hunks: 1
    anchors: text_tower, qwen_image, test_image_texttower_prod_cuda, ConditionedTextTowerOutput
    does: header for text_tower.h; familj image_models
      R: present, T: absent, F: absent; ankaret matt i git show R:src/models/qwen_image/text_tower.h (text_tower=2 forekomster; qwen_image=4 forekomster; test_image_texttower_prod_cuda=1 forekomster; ConditionedTextTowerOutput=2 forekomster)
      ankartier A (T-forekomster 0,0,0,0, R-spridning 53,137,6,4)
      referenser fran inkluderade targets: tests/models/qwen_image/tests.cmake
      ovriga referenser fran R: docs/maintainer/image-integration-points.md, docs/maintainer/image-lane.copy-set.json, docs/research/2026-11-24-image-port-cheap-wins.md, docs/superpowers/plans/2026-10-21-image-memory-admission.md, docs/superpowers/specs/2026-10-31-image-edit-multi-reference-design.md
      storlek 6763 bytes, 99 rader, SHA-256 6542b3598eae7aea

    file: src/models/qwen_image/vision_tower.cu
    category: ours-only
    hunks: 1
    anchors: vision_tower, run_vision_tower, qwen_image, require_patches_within_vision_ledger
    does: CUDA-kalla for vision_tower.cu; familj image_models
      R: present, T: absent, F: absent; ankaret matt i git show R:src/models/qwen_image/vision_tower.cu (vision_tower=3 forekomster; run_vision_tower=1 forekomster; qwen_image=6 forekomster; require_patches_within_vision_ledger=1 forekomster)
      ankartier A/B (T-forekomster 12,0,0,0, R-spridning 21,9,137,4)
      referenser fran inkluderade targets: src/models/qwen_image/sources.cmake, tests/models/qwen_image/tests.cmake
      ovriga referenser fran R: docs/maintainer/image-lane.copy-set.json, docs/maintainer/qwen-image-2-1-variables.md, src/models/qwen_image/image_device_need.h, tests/models/qwen_image/test_image_vision_prod_cuda.cu, tests/test_image_device_need.cpp
      genererad CMake-metadata: src/models/infernix_qwen_image_runtime.vcxproj
      storlek 22545 bytes, 405 rader, SHA-256 0def604583690e62

    file: src/models/qwen_image/vision_tower.h
    category: ours-only
    hunks: 1
    anchors: vision_tower, qwen_image, deepstack_visual_indexes, VisionItemGeometry
    does: header for vision_tower.h; familj image_models
      R: present, T: absent, F: absent; ankaret matt i git show R:src/models/qwen_image/vision_tower.h (vision_tower=2 forekomster; qwen_image=3 forekomster; deepstack_visual_indexes=1 forekomster; VisionItemGeometry=2 forekomster)
      ankartier A/B (T-forekomster 12,0,1,0, R-spridning 21,137,10,7)
      referenser fran inkluderade targets: inga i CMake (96 CMake-filer i R sokta pa filnamn och sokvag)
      ovriga referenser fran R: docs/maintainer/image-lane.copy-set.json, plugins/image/families/qwen_image_2_1_tower.cpp, src/models/qwen3_5/execution/vision.cpp, src/models/qwen3_5/execution/vision_tower.cpp, src/models/qwen4_exp/execution/parameters.cpp
      storlek 3076 bytes, 57 rader, SHA-256 a7aff1ffb0b2b692

    file: src/ops/attn_dit_joint/attn_dit_joint.cpp
    category: ours-only
    hunks: 1
    anchors: attn_dit_joint, attn_dit_joint_block_causal, aligned_to, head_shape
    does: kallfil for attn_dit_joint.cpp; familj image_models
      R: present, T: absent, F: absent; ankaret matt i git show R:src/ops/attn_dit_joint/attn_dit_joint.cpp (attn_dit_joint=18 forekomster; attn_dit_joint_block_causal=1 forekomster; aligned_to=2 forekomster; head_shape=7 forekomster)
      ankartier A/B (T-forekomster 0,0,19,2, R-spridning 32,4,22,1)
      referenser fran inkluderade targets: src/ops/attn_dit_joint/sources.cmake
      ovriga referenser fran R: docs/maintainer/image-lane.copy-set.json, docs/research/2026-11-14-image-plugin-grok-review-verified.md, docs/superpowers/specs/2026-10-31-image-edit-operating-point-design.md, docs/superpowers/specs/2026-10-31-image-edit-prefix-kv-cache-design.md, docs/superpowers/specs/2026-10-31-image-edit-prompt-admission-design.md
      genererad CMake-metadata: src/ops/infernix_image_ops.vcxproj
      storlek 4087 bytes, 95 rader, SHA-256 46fc08c18ae72ccd

    file: src/ops/attn_dit_joint/launch.cu
    category: ours-only
    hunks: 1
    anchors: attn_dit_joint_launch, attn_dit_joint_kernel
    does: CUDA-kalla for launch.cu; familj image_models
      R: present, T: absent, F: absent; ankaret matt i git show R:src/ops/attn_dit_joint/launch.cu (attn_dit_joint_launch=1 forekomster; attn_dit_joint_kernel=2 forekomster)
      ankartier A (T-forekomster 0,0, R-spridning 3,1)
      referenser fran inkluderade targets: src/ops/attn_dit_joint/sources.cmake, src/ops/dit_adaln/sources.cmake, src/ops/kv_cache/sources.cmake, src/ops/rmsnorm_rope/sources.cmake, src/ops/rope_c64/sources.cmake, src/ops/softmax_attention/sources.cmake
      ovriga referenser fran R: bench/ops/bf16_flash_next_sweep.cu, bench/ops/fp8_flash_next_sweep.cu, bench/ops/mxfp8_flash_next_sweep.cu, docs/maintainer/image-lane.copy-set.json, docs/maintainer/qwen3_8-flash-next-design.md
      genererad CMake-metadata: src/ops/infernix_image_ops.vcxproj, src/ops/infernix_nvfp4_non_rdc.vcxproj, src/ops/infernix_ops.vcxproj
      storlek 6036 bytes, 126 rader, SHA-256 b773257c48864ed3

    file: src/ops/attn_dit_joint/launch.h
    category: ours-only
    hunks: 1
    anchors: attn_dit_joint_launch
    does: header for launch.h; familj image_models
      R: present, T: absent, F: absent; ankaret matt i git show R:src/ops/attn_dit_joint/launch.h (attn_dit_joint_launch=1 forekomster)
      ankartier A (T-forekomster 0, R-spridning 3)
      referenser fran inkluderade targets: inga i CMake (96 CMake-filer i R sokta pa filnamn och sokvag)
      ovriga referenser fran R: bench/ops/gated_delta_net_bench.cu, bench/ops/kimi_delta_attention_bench.cu, bench/ops/sliding_window_attention_bench.cu, docs/maintainer/image-lane.copy-set.json, docs/maintainer/qwen3_8-flash-next-design.md
      storlek 576 bytes, 17 rader, SHA-256 4ab9c4d539bc51e7

    file: src/ops/attn_dit_joint/sources.cmake
    category: ours-only
    hunks: 1
    anchors: infernix_image_ops
    does: byggregistrering for sources.cmake; familj image_models
      R: present, T: absent, F: absent; ankaret matt i git show R:src/ops/attn_dit_joint/sources.cmake (infernix_image_ops=1 forekomster)
      ankartier A (T-forekomster 0, R-spridning 10)
      referenser fran inkluderade targets: plugins/image/CMakeLists.txt, src/models/CMakeLists.txt, src/models/qwen4_exp/program_sources.cmake, src/ops/CMakeLists.txt, src/ops/linear/sources.cmake, src/serve/CMakeLists.txt
      ovriga referenser fran R: docs/maintainer/build-system.md, docs/maintainer/image-integration-points.md, docs/maintainer/image-lane.copy-set.json, docs/maintainer/op-development.md, docs/maintainer/qwen3_8-flash-next-design.md
      genererad CMake-metadata: ZERO_CHECK.vcxproj, src/models/infernix_expert_offload_cache.vcxproj, src/models/infernix_model_loading.vcxproj, src/models/infernix_model_runtime.vcxproj
      storlek 133 bytes, 4 rader, SHA-256 382678f3112f9a37

    file: src/ops/dit_adaln/dit_adaln.cpp
    category: ours-only
    hunks: 1
    anchors: dit_adaln, image_joint_range_message, adaln_gate_add_masked, adaln_scale_masked
    does: kallfil for dit_adaln.cpp; familj image_models
      R: present, T: absent, F: absent; ankaret matt i git show R:src/ops/dit_adaln/dit_adaln.cpp (dit_adaln=13 forekomster; image_joint_range_message=1 forekomster; adaln_gate_add_masked=2 forekomster; adaln_scale_masked=2 forekomster)
      ankartier A (T-forekomster 0,0,0,0, R-spridning 26,6,4,7)
      referenser fran inkluderade targets: src/ops/dit_adaln/sources.cmake
      ovriga referenser fran R: docs/maintainer/image-lane.copy-set.json, docs/research/2026-11-14-image-plugin-grok-review-verified.md, docs/superpowers/specs/2026-11-14-image-family-plugin-design.md
      genererad CMake-metadata: src/ops/infernix_image_ops.vcxproj
      storlek 6208 bytes, 141 rader, SHA-256 fa7b3276646d635a

    file: src/ops/dit_adaln/launch.cu
    category: ours-only
    hunks: 1
    anchors: adaln_gate_add_launch, adaln_scale_launch, adaln_gate_add_kernel, adaln_row
    does: CUDA-kalla for launch.cu; familj image_models
      R: present, T: absent, F: absent; ankaret matt i git show R:src/ops/dit_adaln/launch.cu (adaln_gate_add_launch=1 forekomster; adaln_scale_launch=1 forekomster; adaln_gate_add_kernel=2 forekomster; adaln_row=3 forekomster)
      ankartier A (T-forekomster 0,0,0,0, R-spridning 3,3,1,1)
      referenser fran inkluderade targets: src/ops/attn_dit_joint/sources.cmake, src/ops/dit_adaln/sources.cmake, src/ops/kv_cache/sources.cmake, src/ops/rmsnorm_rope/sources.cmake, src/ops/rope_c64/sources.cmake, src/ops/softmax_attention/sources.cmake
      ovriga referenser fran R: bench/ops/bf16_flash_next_sweep.cu, bench/ops/fp8_flash_next_sweep.cu, bench/ops/mxfp8_flash_next_sweep.cu, docs/maintainer/image-lane.copy-set.json, docs/maintainer/qwen3_8-flash-next-design.md
      genererad CMake-metadata: src/ops/infernix_image_ops.vcxproj, src/ops/infernix_nvfp4_non_rdc.vcxproj, src/ops/infernix_ops.vcxproj
      storlek 4822 bytes, 93 rader, SHA-256 e86f8fae96ddb4c2

    file: src/ops/dit_adaln/launch.h
    category: ours-only
    hunks: 1
    anchors: adaln_gate_add_launch
    does: header for launch.h; familj image_models
      R: present, T: absent, F: absent; ankaret matt i git show R:src/ops/dit_adaln/launch.h (adaln_gate_add_launch=1 forekomster)
      ankartier A (T-forekomster 0, R-spridning 3)
      referenser fran inkluderade targets: inga i CMake (96 CMake-filer i R sokta pa filnamn och sokvag)
      ovriga referenser fran R: bench/ops/gated_delta_net_bench.cu, bench/ops/kimi_delta_attention_bench.cu, bench/ops/sliding_window_attention_bench.cu, docs/maintainer/image-lane.copy-set.json, docs/maintainer/qwen3_8-flash-next-design.md
      storlek 893 bytes, 22 rader, SHA-256 3ed5cd8626f9318e

    file: src/ops/dit_adaln/sources.cmake
    category: ours-only
    hunks: 1
    anchors: infernix_image_ops
    does: byggregistrering for sources.cmake; familj image_models
      R: present, T: absent, F: absent; ankaret matt i git show R:src/ops/dit_adaln/sources.cmake (infernix_image_ops=1 forekomster)
      ankartier A (T-forekomster 0, R-spridning 10)
      referenser fran inkluderade targets: plugins/image/CMakeLists.txt, src/models/CMakeLists.txt, src/models/qwen4_exp/program_sources.cmake, src/ops/CMakeLists.txt, src/ops/linear/sources.cmake, src/serve/CMakeLists.txt
      ovriga referenser fran R: docs/maintainer/build-system.md, docs/maintainer/image-integration-points.md, docs/maintainer/image-lane.copy-set.json, docs/maintainer/op-development.md, docs/maintainer/qwen3_8-flash-next-design.md
      genererad CMake-metadata: ZERO_CHECK.vcxproj, src/models/infernix_expert_offload_cache.vcxproj, src/models/infernix_model_loading.vcxproj, src/models/infernix_model_runtime.vcxproj
      storlek 128 bytes, 4 rader, SHA-256 c6f421e26e1e19df

    file: src/ops/vae_decoder/launch.cu
    category: ours-only
    hunks: 1
    anchors: vae_conv2d_stride2_launch, vae_spatial_attn_launch, vae_upsample2x_launch, vae_avg_down_launch
    does: CUDA-kalla for launch.cu; familj image_models
      R: present, T: absent, F: absent; ankaret matt i git show R:src/ops/vae_decoder/launch.cu (vae_conv2d_stride2_launch=1 forekomster; vae_spatial_attn_launch=1 forekomster; vae_upsample2x_launch=1 forekomster; vae_avg_down_launch=1 forekomster)
      ankartier A (T-forekomster 0,0,0,0, R-spridning 3,3,3,3)
      referenser fran inkluderade targets: src/ops/attn_dit_joint/sources.cmake, src/ops/dit_adaln/sources.cmake, src/ops/kv_cache/sources.cmake, src/ops/rmsnorm_rope/sources.cmake, src/ops/rope_c64/sources.cmake, src/ops/softmax_attention/sources.cmake
      ovriga referenser fran R: bench/ops/bf16_flash_next_sweep.cu, bench/ops/fp8_flash_next_sweep.cu, bench/ops/mxfp8_flash_next_sweep.cu, docs/maintainer/image-lane.copy-set.json, docs/maintainer/qwen3_8-flash-next-design.md
      genererad CMake-metadata: src/ops/infernix_image_ops.vcxproj, src/ops/infernix_nvfp4_non_rdc.vcxproj, src/ops/infernix_ops.vcxproj
      storlek 16743 bytes, 339 rader, SHA-256 44946ca29f16bede

    file: src/ops/vae_decoder/launch.h
    category: ours-only
    hunks: 1
    anchors: vae_conv2d_stride2_launch
    does: header for launch.h; familj image_models
      R: present, T: absent, F: absent; ankaret matt i git show R:src/ops/vae_decoder/launch.h (vae_conv2d_stride2_launch=1 forekomster)
      ankartier A (T-forekomster 0, R-spridning 3)
      referenser fran inkluderade targets: inga i CMake (96 CMake-filer i R sokta pa filnamn och sokvag)
      ovriga referenser fran R: bench/ops/gated_delta_net_bench.cu, bench/ops/kimi_delta_attention_bench.cu, bench/ops/sliding_window_attention_bench.cu, docs/maintainer/image-lane.copy-set.json, docs/maintainer/qwen3_8-flash-next-design.md
      storlek 1115 bytes, 30 rader, SHA-256 9889bb6d3963a8cf

    file: src/ops/vae_decoder/sources.cmake
    category: ours-only
    hunks: 1
    anchors: infernix_image_ops
    does: byggregistrering for sources.cmake; familj image_models
      R: present, T: absent, F: absent; ankaret matt i git show R:src/ops/vae_decoder/sources.cmake (infernix_image_ops=1 forekomster)
      ankartier A (T-forekomster 0, R-spridning 10)
      referenser fran inkluderade targets: plugins/image/CMakeLists.txt, src/models/CMakeLists.txt, src/models/qwen4_exp/program_sources.cmake, src/ops/CMakeLists.txt, src/ops/linear/sources.cmake, src/serve/CMakeLists.txt
      ovriga referenser fran R: docs/maintainer/build-system.md, docs/maintainer/image-integration-points.md, docs/maintainer/image-lane.copy-set.json, docs/maintainer/op-development.md, docs/maintainer/qwen3_8-flash-next-design.md
      genererad CMake-metadata: ZERO_CHECK.vcxproj, src/models/infernix_expert_offload_cache.vcxproj, src/models/infernix_model_loading.vcxproj, src/models/infernix_model_runtime.vcxproj
      storlek 130 bytes, 4 rader, SHA-256 97181b2cddea7f2c

    file: src/ops/vae_decoder/vae_decoder.cpp
    category: ours-only
    hunks: 1
    anchors: vae_decoder, vae_conv2d_stride2_launch, upsample_nearest_2x, is_bf16_contiguous
    does: kallfil for vae_decoder.cpp; familj image_models
      R: present, T: absent, F: absent; ankaret matt i git show R:src/ops/vae_decoder/vae_decoder.cpp (vae_decoder=2 forekomster; vae_conv2d_stride2_launch=1 forekomster; upsample_nearest_2x=4 forekomster; is_bf16_contiguous=9 forekomster)
      ankartier A (T-forekomster 0,0,0,0, R-spridning 25,3,7,1)
      referenser fran inkluderade targets: src/ops/vae_decoder/sources.cmake
      ovriga referenser fran R: docs/maintainer/image-lane.copy-set.json
      genererad CMake-metadata: src/ops/infernix_image_ops.vcxproj
      storlek 6816 bytes, 132 rader, SHA-256 3ee80cdb722185f0

    file: tests/ops/linear/test_linear_noalias.cpp
    category: ours-only
    hunks: 1
    anchors: validate_linear_semantics, expect_alias_rejected
    does: kallfil for test_linear_noalias.cpp; familj image_models
      R: present, T: absent, F: absent; ankaret matt i git show R:tests/ops/linear/test_linear_noalias.cpp (validate_linear_semantics=1 forekomster; expect_alias_rejected=3 forekomster)
      ankartier A/B (T-forekomster 1,0, R-spridning 3,1)
      referenser fran inkluderade targets: tests/ops/linear/tests.cmake
      ovriga referenser fran R: docs/maintainer/image-lane.copy-set.json, tools/image_lane_copy_set.py
      genererad CMake-metadata: tests/infernix_linear_noalias_test.vcxproj
      storlek 2388 bytes, 67 rader, SHA-256 a8a46007c4787c11

    file: tests/ops/test_attn_dit_joint.cu
    category: ours-only
    hunks: 1
    anchors: from_bf16, make_case
    does: CUDA-kalla for test_attn_dit_joint.cu; familj image_models
      R: present, T: absent, F: absent; ankaret matt i git show R:tests/ops/test_attn_dit_joint.cu (from_bf16=5 forekomster; make_case=2 forekomster)
      ankartier B (T-forekomster 3,4, R-spridning 25,3)
      referenser fran inkluderade targets: tests/ops/image_lane.tests.cmake
      ovriga referenser fran R: docs/maintainer/image-lane.copy-set.json
      genererad CMake-metadata: tests/infernix_attn_dit_joint_test.vcxproj
      storlek 7052 bytes, 170 rader, SHA-256 4be7e11c7900a4ca

    file: tests/ops/test_dit_adaln.cu
    category: ours-only
    hunks: 1
    anchors: from_bf16, run_scale, run_gate
    does: CUDA-kalla for test_dit_adaln.cu; familj image_models
      R: present, T: absent, F: absent; ankaret matt i git show R:tests/ops/test_dit_adaln.cu (from_bf16=3 forekomster; run_scale=6 forekomster; run_gate=4 forekomster)
      ankartier B (T-forekomster 3,1,5, R-spridning 25,2,2)
      referenser fran inkluderade targets: tests/ops/image_lane.tests.cmake
      ovriga referenser fran R: docs/maintainer/image-lane.copy-set.json
      genererad CMake-metadata: tests/infernix_dit_adaln_test.vcxproj
      storlek 7970 bytes, 182 rader, SHA-256 3f775b6b9dcbbde7

    file: tests/ops/test_image_joint_limits.cpp
    category: ours-only
    hunks: 1
    anchors: make_chat_image_tool_definition, accepts_past_the_ceiling_check, entry_adaln_gate_add_masked, entry_adaln_scale_masked
    does: kallfil for test_image_joint_limits.cpp; familj image_models
      R: present, T: absent, F: absent; ankaret matt i git show R:tests/ops/test_image_joint_limits.cpp (make_chat_image_tool_definition=1 forekomster; accepts_past_the_ceiling_check=3 forekomster; entry_adaln_gate_add_masked=2 forekomster; entry_adaln_scale_masked=2 forekomster)
      ankartier A (T-forekomster 0,0,0,0, R-spridning 7,1,1,1)
      referenser fran inkluderade targets: tests/ops/image_lane.tests.cmake
      ovriga referenser fran R: docs/maintainer/image-lane.copy-set.json
      genererad CMake-metadata: tests/infernix_image_joint_limits_test.vcxproj
      storlek 11580 bytes, 227 rader, SHA-256 65df8c2fdf538e36

## Familj: image_serve (29 filer)

    file: src/serve/image_chat_hook.h
    category: ours-only
    hunks: 1
    anchors: image_chat_hook, chat_image_missing_url_suffix, ImageModule, HttpServer
    does: header for image_chat_hook.h; familj image_serve
      R: present, T: absent, F: absent; ankaret matt i git show R:src/serve/image_chat_hook.h (image_chat_hook=2 forekomster; chat_image_missing_url_suffix=1 forekomster; ImageModule=11 forekomster; HttpServer=4 forekomster)
      ankartier A/B (T-forekomster 0,0,0,13, R-spridning 18,7,21,26)
      referenser fran inkluderade targets: plugins/image/CMakeLists.txt, src/serve/CMakeLists.txt
      ovriga referenser fran R: docs/maintainer/image-integration-points.md, docs/maintainer/image-lane.copy-set.json, plugins/image/serve/image_module.h, src/serve/anthropic_messages_http.cpp, src/serve/anthropic_messages_response.cpp
      storlek 9299 bytes, 139 rader, SHA-256 827a543d52dc072f

    file: src/serve/image_generation_service.h
    category: ours-only
    hunks: 1
    anchors: image_generation_not_configured, GeneratedImageRetention, ImageGenerationService, ImageInterludeInFlight
    does: header for image_generation_service.h; familj image_serve
      R: present, T: absent, F: absent; ankaret matt i git show R:src/serve/image_generation_service.h (image_generation_not_configured=2 forekomster; GeneratedImageRetention=5 forekomster; ImageGenerationService=2 forekomster; ImageInterludeInFlight=2 forekomster)
      ankartier A (T-forekomster 0,0,0,0, R-spridning 17,7,24,7)
      referenser fran inkluderade targets: inga i CMake (96 CMake-filer i R sokta pa filnamn och sokvag)
      ovriga referenser fran R: bench/image/image_stage_bench.cpp, docs/maintainer/image-integration-points.md, docs/maintainer/image-lane.copy-set.json, docs/maintainer/qwen-image-2-1-variables.md, docs/research/2026-11-24-image-edit-port-assessment.md
      storlek 26824 bytes, 396 rader, SHA-256 613a022961c642f4
      (matt 2026-12-28 i arbetstradet efter granskningsrunden pa stranga gatans lanpris: Fit-radens kommentar
      sager nu VAR granten jamfors (i generate(), inne i interludet, fore family_.execute), och
      Dependencies-flagans kommentar namner de tva nekningsstallena - forhandsgatan pa publicerad snapshot,
      fore dorr, och lanetiden pa beviljat lan, bakom dorr - och sager att flaggan kopplar lanets losfte,
      inte en matt tidvinst (i samma fonstret var det pinned passet 76999 ms och det pageable 40184 ms)
      och namner den oppna mattningen: varfor det pinned passet kostade mer an det pageable)

    file: src/serve/image_job_progress.h
    category: ours-only
    hunks: 1
    anchors: progress_clock_now
    does: header for image_job_progress.h; familj image_serve
      R: present, T: absent, F: absent; ankaret matt i git show R:src/serve/image_job_progress.h (progress_clock_now=1 forekomster)
      ankartier A (T-forekomster 0, R-spridning 2)
      referenser fran inkluderade targets: inga i CMake (96 CMake-filer i R sokta pa filnamn och sokvag)
      ovriga referenser fran R: bench/image/image_stage_bench.cpp, docs/maintainer/image-integration-points.md, docs/maintainer/image-lane.copy-set.json, docs/superpowers/plans/2026-10-21-image-heartbeat-progress.md, include/infernix/image/job_helpers.h
      storlek 1284 bytes, 25 rader, SHA-256 076a545c0130320b

    file: src/serve/image_job_store.h
    category: ours-only
    hunks: 1
    anchors: image_job_transition_rejected, StoredImageJob, ImageJobState, ImageJobStore
    does: header for image_job_store.h; familj image_serve
      R: present, T: absent, F: absent; ankaret matt i git show R:src/serve/image_job_store.h (image_job_transition_rejected=1 forekomster; StoredImageJob=6 forekomster; ImageJobState=6 forekomster; ImageJobStore=2 forekomster)
      ankartier A (T-forekomster 0,0,0,0, R-spridning 3,6,5,16)
      referenser fran inkluderade targets: inga i CMake (96 CMake-filer i R sokta pa filnamn och sokvag)
      ovriga referenser fran R: docs/maintainer/image-integration-points.md, docs/maintainer/image-lane.copy-set.json, docs/research/2026-11-14-image-plugin-grok-review-verified.md, docs/research/2026-11-24-image-port-cheap-wins.md, docs/superpowers/plans/2026-10-21-image-heartbeat-progress.md
      storlek 5912 bytes, 120 rader, SHA-256 f8153fada98eaf98

    file: src/serve/image_serve_options.h
    category: ours-only
    hunks: 1
    anchors: image_serve_options, validate_image_options
    does: header for image_serve_options.h; familj image_serve
      R: present, T: absent, F: absent; ankaret matt i git show R:src/serve/image_serve_options.h (image_serve_options=1 forekomster; validate_image_options=1 forekomster)
      ankartier A (T-forekomster 0,0, R-spridning 8,4)
      referenser fran inkluderade targets: src/serve/CMakeLists.txt
      ovriga referenser fran R: docs/maintainer/image-integration-points.md, docs/maintainer/image-lane.copy-set.json, src/serve/image_serve_options.cpp, src/serve/serve_options.cpp
      storlek 2329 bytes, 42 rader, SHA-256 366a74675a41ae77

    file: src/serve/image_startup.h
    category: ours-only
    hunks: 1
    anchors: image_startup, GeneratedImageRetention, ImageGenerationService, GenerationService
    does: header for image_startup.h; familj image_serve
      R: present, T: absent, F: absent; ankaret matt i git show R:src/serve/image_startup.h (image_startup=1 forekomster; GeneratedImageRetention=2 forekomster; ImageGenerationService=2 forekomster; GenerationService=4 forekomster)
      ankartier A/B (T-forekomster 0,0,0,16, R-spridning 14,7,24,38)
      referenser fran inkluderade targets: inga i CMake (96 CMake-filer i R sokta pa filnamn och sokvag)
      ovriga referenser fran R: apps/serve/main.cpp, docs/maintainer/image-integration-points.md, docs/maintainer/image-lane.copy-set.json, src/serve/image_startup.cpp
      storlek 4875 bytes, 81 rader, SHA-256 6120d367fdbbb6c8

    file: src/serve/openai_images.h
    category: ours-only
    hunks: 1
    anchors: openai_images, image_prompt_enhancer_unavailable, ImageResponseFormat, OpenAIImagesRequest
    does: header for openai_images.h; familj image_serve
      R: present, T: absent, F: absent; ankaret matt i git show R:src/serve/openai_images.h (openai_images=4 forekomster; image_prompt_enhancer_unavailable=1 forekomster; ImageResponseFormat=2 forekomster; OpenAIImagesRequest=4 forekomster)
      ankartier A (T-forekomster 0,0,0,0, R-spridning 59,13,7,21)
      referenser fran inkluderade targets: inga i CMake (96 CMake-filer i R sokta pa filnamn och sokvag)
      ovriga referenser fran R: bench/image/image_stage_bench.cpp, docs/maintainer/image-integration-points.md, docs/maintainer/image-lane.copy-set.json, docs/maintainer/qwen-image-2-1-variables.md, docs/research/2026-11-14-image-plugin-grok-review-verified.md
      storlek 18374 bytes, 262 rader, SHA-256 5d66f9653fcd3b17

    file: src/serve/openai_images_http.cpp
    category: ours-only
    hunks: 1
    anchors: parse_openai_images_edit_request, write_image_not_configured, edit_body_from_multipart, handle_image_artifact
    does: kallfil for openai_images_http.cpp; familj image_serve
      R: present, T: absent, F: absent; ankaret matt i git show R:src/serve/openai_images_http.cpp (parse_openai_images_edit_request=3 forekomster; write_image_not_configured=2 forekomster; edit_body_from_multipart=2 forekomster; handle_image_artifact=1 forekomster)
      ankartier A (T-forekomster 0,0,0,0, R-spridning 6,4,7,8)
      referenser fran inkluderade targets: src/serve/CMakeLists.txt, src/serve/image_lane.sources.cmake
      ovriga referenser fran R: docs/maintainer/image-integration-points.md, docs/maintainer/image-lane.copy-set.json, docs/maintainer/qwen-image-2-1-variables.md, docs/research/2026-11-14-image-plugin-grok-review-verified.md, docs/research/2026-11-24-image-port-cheap-wins.md
      genererad CMake-metadata: src/serve/infernix_serve.vcxproj
      storlek 18253 bytes, 338 rader, SHA-256 094efaee8ecc611b

    file: src/serve/prompt_enhancer.h
    category: ours-only
    hunks: 1
    anchors: prompt_enhancer, image_prompt_enhancer_unavailable, EnhancerAnswer, PromptEnhancer
    does: header for prompt_enhancer.h; familj image_serve
      R: present, T: absent, F: absent; ankaret matt i git show R:src/serve/prompt_enhancer.h (prompt_enhancer=7 forekomster; image_prompt_enhancer_unavailable=1 forekomster; EnhancerAnswer=3 forekomster; PromptEnhancer=3 forekomster)
      ankartier A (T-forekomster 0,0,0,0, R-spridning 37,13,5,14)
      referenser fran inkluderade targets: inga i CMake (96 CMake-filer i R sokta pa filnamn och sokvag)
      ovriga referenser fran R: docs/maintainer/image-integration-points.md, docs/maintainer/image-lane.copy-set.json, src/serve/image_generation_service.h, src/serve/prompt_enhancer.cpp, tests/test_prompt_enhancer.cpp
      storlek 5409 bytes, 96 rader, SHA-256 3aa1c71f8f057561

    file: src/serve/reference_image.h
    category: ours-only
    hunks: 1
    anchors: reference_image, composite_rgba_over_white
    does: header for reference_image.h; familj image_serve
      R: present, T: absent, F: absent; ankaret matt i git show R:src/serve/reference_image.h (reference_image=2 forekomster; composite_rgba_over_white=1 forekomster)
      ankartier A (T-forekomster 0,0, R-spridning 43,4)
      referenser fran inkluderade targets: inga i CMake (96 CMake-filer i R sokta pa filnamn och sokvag)
      ovriga referenser fran R: bench/image/image_stage_bench.cpp, docs/maintainer/image-lane.copy-set.json, docs/superpowers/plans/2026-10-21-image-memory-admission.md, docs/superpowers/plans/2026-10-31-image-edit-lanczos-resize.md, docs/superpowers/specs/2026-10-31-image-edit-canvas-aspect-design.md
      storlek 7846 bytes, 110 rader, SHA-256 8c4bb18265fd9421

    file: tests/convert/fixtures/qwen_image_scheduler_config.json
    category: ours-only
    hunks: 1
    anchors: use_exponential_sigmas, use_dynamic_shifting, num_train_timesteps, stochastic_sampling
    does: JSON-data for qwen_image_scheduler_config.json; familj image_serve
      R: present, T: absent, F: absent; ankaret matt i git show R:tests/convert/fixtures/qwen_image_scheduler_config.json (use_exponential_sigmas=1 forekomster; use_dynamic_shifting=1 forekomster; num_train_timesteps=1 forekomster; stochastic_sampling=1 forekomster)
      ankartier A (T-forekomster 0,0,0,0, R-spridning 5,6,13,6)
      referenser fran inkluderade targets: inga i CMake (96 CMake-filer i R sokta pa filnamn och sokvag)
      ovriga referenser fran R: .gitattributes, docs/maintainer/image-lane.copy-set.json, docs/maintainer/qwen-image-2-1-variables.md, tests/convert/test_qwen_image_scheduler.py, tests/models/qwen_image/scheduler_constants_fixture.h
      storlek 485 bytes, 18 rader, SHA-256 5895f3a167c14a96

    file: tests/convert/fixtures/qwen_image_vae_config.json
    category: ours-only
    hunks: 1
    anchors: scale_factor_temporal, scale_factor_spatial, temperal_downsample, _diffusers_version
    does: JSON-data for qwen_image_vae_config.json; familj image_serve
      R: present, T: absent, F: absent; ankaret matt i git show R:tests/convert/fixtures/qwen_image_vae_config.json (scale_factor_temporal=1 forekomster; scale_factor_spatial=1 forekomster; temperal_downsample=1 forekomster; _diffusers_version=1 forekomster)
      ankartier A (T-forekomster 0,0,0,0, R-spridning 1,7,5,5)
      referenser fran inkluderade targets: inga i CMake (96 CMake-filer i R sokta pa filnamn och sokvag)
      ovriga referenser fran R: .gitattributes, docs/maintainer/image-lane.copy-set.json, src/models/qwen_image/artifact_constants.h, src/models/qwen_image/image_pipeline.cu, tests/models/qwen_image/vae_topology_fixture.h
      storlek 2079 bytes, 161 rader, SHA-256 9785d527b278cb8b

    file: tests/convert/test_qwen_image_scheduler.py
    category: ours-only
    hunks: 1
    anchors: SCHEDULER, test_scheduler_document_holds_every_field_the_reference_checkpoint_ships, test_committed_fixture_is_the_reference_checkpoint_file_byte_for_byte, test_a_scheduler_document_that_is_not_valid_json_refuses_conversion
    does: Python-verktyg for test_qwen_image_scheduler.py; familj image_serve
      R: present, T: absent, F: absent; ankaret matt i git show R:tests/convert/test_qwen_image_scheduler.py (SCHEDULER=6 forekomster; test_scheduler_document_holds_every_field_the_reference_checkpoint_ships=2 forekomster; test_committed_fixture_is_the_reference_checkpoint_file_byte_for_byte=1 forekomster; test_a_scheduler_document_that_is_not_valid_json_refuses_conversion=1 forekomster)
      ankartier A/B (T-forekomster 1,0,0,0, R-spridning 5,2,2,1)
      referenser fran inkluderade targets: inga i CMake (96 CMake-filer i R sokta pa filnamn och sokvag)
      ovriga referenser fran R: .gitattributes, docs/maintainer/image-lane.copy-set.json, tests/models/qwen_image/scheduler_constants_fixture.h
      storlek 14720 bytes, 328 rader, SHA-256 f10dbb1565493800

    file: tests/image/fake_family.h
    category: ours-only
    hunks: 1
    anchors: fake_family, prepare_qwen_image_2_1_from_facts, need_step, Rendered
    does: header for fake_family.h; familj image_serve
      R: present, T: absent, F: absent; ankaret matt i git show R:tests/image/fake_family.h (fake_family=2 forekomster; prepare_qwen_image_2_1_from_facts=2 forekomster; need_step=3 forekomster; Rendered=12 forekomster)
      ankartier A/B (T-forekomster 0,0,0,18, R-spridning 6,4,1,18)
      referenser fran inkluderade targets: tests/cmake/image_lane_tests.cmake
      ovriga referenser fran R: docs/maintainer/image-lane.copy-set.json, docs/superpowers/plans/2026-11-14-image-family-plugin.md, tests/image/test_image_module.cpp, tests/test_image_generation_service.cpp
      storlek 18520 bytes, 361 rader, SHA-256 ce8ded5d8e7d2520

    file: tests/image/test_image_family_selection.cpp
    category: ours-only
    hunks: 1
    anchors: prepare_qwen_image_2_1_from_facts
    does: kallfil for test_image_family_selection.cpp; familj image_serve
      R: present, T: absent, F: absent; ankaret matt i git show R:tests/image/test_image_family_selection.cpp (prepare_qwen_image_2_1_from_facts=2 forekomster)
      ankartier A (T-forekomster 0, R-spridning 4)
      referenser fran inkluderade targets: tests/cmake/image_lane_tests.cmake
      ovriga referenser fran R: docs/maintainer/image-lane.copy-set.json, docs/superpowers/plans/2026-11-14-image-family-plugin.md
      genererad CMake-metadata: tests/infernix_image_family_selection_test.vcxproj
      storlek 11619 bytes, 216 rader, SHA-256 a70078535846f0e1

    file: tests/image/test_image_module.cpp
    category: ours-only
    hunks: 1
    anchors: test_the_rounds_run_through_the_module, test_the_lane_without_a_pipeline, test_the_lane_with_a_pipeline, give_route_captures
    does: kallfil for test_image_module.cpp; familj image_serve
      R: present, T: absent, F: absent; ankaret matt i git show R:tests/image/test_image_module.cpp (test_the_rounds_run_through_the_module=2 forekomster; test_the_lane_without_a_pipeline=2 forekomster; test_the_lane_with_a_pipeline=2 forekomster; give_route_captures=3 forekomster)
      ankartier A (T-forekomster 0,0,0,0, R-spridning 1,1,1,1)
      referenser fran inkluderade targets: tests/cmake/image_lane_tests.cmake
      ovriga referenser fran R: docs/maintainer/image-integration-points.md, docs/maintainer/image-lane.copy-set.json, tests/test_http_routes.cpp
      genererad CMake-metadata: tests/infernix_image_module_test.vcxproj
      storlek 26782 bytes, 474 rader, SHA-256 8861ac18db348271

    file: tests/prompt_enhancer/test_pe_worker_int8.py
    category: ours-only
    hunks: 1
    anchors: test_forward_matches_the_linear_it_replaces_within_the_grid_bound, QuantizeWeightTest, Int8LinearTest, dequantize
    does: Python-verktyg for test_pe_worker_int8.py; familj image_serve
      R: present, T: absent, F: absent; ankaret matt i git show R:tests/prompt_enhancer/test_pe_worker_int8.py (test_forward_matches_the_linear_it_replaces_within_the_grid_bound=1 forekomster; QuantizeWeightTest=1 forekomster; Int8LinearTest=1 forekomster; dequantize=7 forekomster)
      ankartier A/B (T-forekomster 0,0,0,47, R-spridning 1,1,1,60)
      referenser fran inkluderade targets: inga i CMake (96 CMake-filer i R sokta pa filnamn och sokvag)
      ovriga referenser fran R: docs/maintainer/image-lane.copy-set.json, tools/prompt_enhancer/pe_worker.py
      storlek 7198 bytes, 140 rader, SHA-256 006908ec5804d85b

    file: tests/prompt_enhancer/test_pe_worker_prequantized_load.py
    category: ours-only
    hunks: 1
    anchors: test_rope_tables_are_the_config_and_not_uninitialized_memory, PARTIAL_ROTARY_FACTOR, PrequantizedLoadTest, VISION_CONFIG
    does: Python-verktyg for test_pe_worker_prequantized_load.py; familj image_serve
      R: present, T: absent, F: absent; ankaret matt i git show R:tests/prompt_enhancer/test_pe_worker_prequantized_load.py (test_rope_tables_are_the_config_and_not_uninitialized_memory=1 forekomster; PARTIAL_ROTARY_FACTOR=4 forekomster; PrequantizedLoadTest=1 forekomster; VISION_CONFIG=2 forekomster)
      ankartier A (T-forekomster 0,0,0,0, R-spridning 1,1,1,1)
      referenser fran inkluderade targets: inga i CMake (96 CMake-filer i R sokta pa filnamn och sokvag)
      ovriga referenser fran R: docs/maintainer/image-lane.copy-set.json
      storlek 11763 bytes, 246 rader, SHA-256 bf967a07b0843fef

    file: tests/prompt_enhancer/test_pe_worker_stop_tokens.py
    category: ours-only
    hunks: 1
    anchors: test_keeps_the_end_of_text_token_the_generation_config_stops_on, RewriteStopTokenTest, StopTokenIdsTest, FULL_CHECKPOINT
    does: Python-verktyg for test_pe_worker_stop_tokens.py; familj image_serve
      R: present, T: absent, F: absent; ankaret matt i git show R:tests/prompt_enhancer/test_pe_worker_stop_tokens.py (test_keeps_the_end_of_text_token_the_generation_config_stops_on=1 forekomster; RewriteStopTokenTest=1 forekomster; StopTokenIdsTest=1 forekomster; FULL_CHECKPOINT=5 forekomster)
      ankartier A (T-forekomster 0,0,0,0, R-spridning 1,1,1,1)
      referenser fran inkluderade targets: inga i CMake (96 CMake-filer i R sokta pa filnamn och sokvag)
      ovriga referenser fran R: docs/maintainer/image-lane.copy-set.json
      storlek 6557 bytes, 176 rader, SHA-256 629a2ea0150f94a5

    file: tests/runtime/test_image_device_lease_facade.cpp
    category: ours-only
    hunks: 1
    anchors: IMAGE_DEVICE_LEASE_FACADE_TEST, end_image_quiesce_publish, abort_quiesce_to_running, mark_interlude_degraded
    does: kallfil for test_image_device_lease_facade.cpp; familj image_serve
      R: present, T: absent, F: absent; ankaret matt i git show R:tests/runtime/test_image_device_lease_facade.cpp (IMAGE_DEVICE_LEASE_FACADE_TEST=2 forekomster; end_image_quiesce_publish=1 forekomster; abort_quiesce_to_running=1 forekomster; mark_interlude_degraded=1 forekomster)
      ankartier A (T-forekomster 0,0,0,0, R-spridning 1,3,5,5)
      referenser fran inkluderade targets: tests/cmake/RuntimeTests.cmake
      ovriga referenser fran R: docs/maintainer/image-integration-points.md, docs/maintainer/image-lane.copy-set.json, docs/superpowers/plans/2026-11-14-image-family-plugin.md
      genererad CMake-metadata: tests/infernix_image_device_lease_facade_test.vcxproj
      storlek 21790 bytes, 401 rader, SHA-256 2a70f14a39886d03
      (rad 1b tillagd 2026-12-28: probe_fit bair de fyra publicerade lan-avlastningarna - lendable, pageable
      records, release under fan, och lanets dorrar - och ror ALDRIG tierens levande releasing(), som muterar
      dess release-lista fran engine-traden)

    file: tests/test_chat_image_tool.cpp
    category: ours-only
    hunks: 1
    anchors: test_chat_renderer_keeps_client_call_numbering_dense, test_schema_states_the_contract_it_validates_against, test_anthropic_renderer_hides_the_server_run_call, test_responses_renderer_hides_the_server_run_call
    does: kallfil for test_chat_image_tool.cpp; familj image_serve
      R: present, T: absent, F: absent; ankaret matt i git show R:tests/test_chat_image_tool.cpp (test_chat_renderer_keeps_client_call_numbering_dense=2 forekomster; test_schema_states_the_contract_it_validates_against=2 forekomster; test_anthropic_renderer_hides_the_server_run_call=2 forekomster; test_responses_renderer_hides_the_server_run_call=2 forekomster)
      ankartier A (T-forekomster 0,0,0,0, R-spridning 1,1,2,2)
      referenser fran inkluderade targets: tests/cmake/image_lane_tests.cmake
      ovriga referenser fran R: docs/maintainer/image-integration-points.md, docs/maintainer/image-lane.copy-set.json, docs/superpowers/plans/2026-10-21-image-heartbeat-progress.md, docs/superpowers/plans/2026-10-21-image-memory-admission.md, docs/superpowers/plans/2026-10-22-image-chat-args-retention.md
      genererad CMake-metadata: tests/infernix_chat_image_tool_test.vcxproj
      storlek 82408 bytes, 1435 rader, SHA-256 bd52cbb6308abca1

    file: tests/test_image_device_need.cpp
    category: ours-only
    hunks: 1
    anchors: test_image_device_need, test_resident_ledger_citations_resolve_and_the_constant_is_gone, test_the_loop_site_refuses_its_own_plane_before_the_first_step, test_reference_encode_peak_joins_the_admission_as_a_maximum
    does: kallfil for test_image_device_need.cpp; familj image_serve
      R: present, T: absent, F: absent; ankaret matt i git show R:tests/test_image_device_need.cpp (test_image_device_need=47 forekomster; test_resident_ledger_citations_resolve_and_the_constant_is_gone=2 forekomster; test_the_loop_site_refuses_its_own_plane_before_the_first_step=2 forekomster; test_reference_encode_peak_joins_the_admission_as_a_maximum=2 forekomster)
      ankartier A (T-forekomster 0,0,0,0, R-spridning 14,1,1,2)
      referenser fran inkluderade targets: tests/cmake/image_lane_tests.cmake, tests/models/qwen_image/tests.cmake
      ovriga referenser fran R: docs/maintainer/image-lane.copy-set.json, docs/research/2026-11-29-image-lane-open-defects.md, docs/superpowers/plans/2026-10-21-image-memory-admission.md, docs/superpowers/plans/2026-11-29-image-need-ledger.md, src/models/qwen_image/image_device_need.h
      genererad CMake-metadata: tests/infernix_image_device_need_test.vcxproj
      storlek 278946 bytes, 3880 rader, SHA-256 71bb7021ce93a330

    file: tests/test_image_generation_service.cpp
    category: ours-only
    hunks: 1
    anchors: expected_dit_max_top_level_object_bytes, fixed_reference_renderer, fixed_resident_ledger, fixed_vae_topology
    does: kallfil for test_image_generation_service.cpp; familj image_serve
      R: present, T: absent, F: absent; ankaret matt i git show R:tests/test_image_generation_service.cpp (expected_dit_max_top_level_object_bytes=2 forekomster; fixed_reference_renderer=2 forekomster; fixed_resident_ledger=3 forekomster; fixed_vae_topology=4 forekomster)
      ankartier A (T-forekomster 0,0,0,0, R-spridning 4,1,1,1)
      referenser fran inkluderade targets: tests/cmake/image_lane_tests.cmake
      ovriga referenser fran R: docs/maintainer/image-lane.copy-set.json, docs/superpowers/plans/2026-10-21-image-heartbeat-progress.md, docs/superpowers/plans/2026-10-21-image-memory-admission.md, docs/superpowers/plans/2026-11-14-image-family-plugin.md, docs/superpowers/specs/2026-10-31-image-edit-failure-taxonomy-design.md
      genererad CMake-metadata: tests/infernix_image_generation_service_test.vcxproj
      storlek 217845 bytes, 3423 rader, SHA-256 ad433fbcc3e70f6e
      (matt 2026-12-28 i arbetstradet efter granskningsrunden pa stranga gatans lanpris: FakeRunner far
      host_pin_granted, som rad 1822-1824 satter - 1822 nekas (503 image_host_pin_insufficient, meddelandet
      namnar beviljat 2523 MiB mot priset 6658 MiB) och kraver att posten nar Failed sa den ar stadbart och
      platsen kommer tillbaka, 1823 betjanas nar lanet tackar priset, 1824 betjanas av-stalld gatan trots kort
      lan; tidigare rad 1821 oforandrad; texten i 1822/1824 pekar nu pa ratt matt pass fran
      blackout-fonstret; ny rad 1825 har priset och lanet inuti samma MiB sa byte-exaktheten och avrustningen
      ar bundna (priset avrustat upp till 6659, lanet avrustat ned till 6658 - en jamlik text i nekandet
      faltar rad 3); de fyra ankarna ovan ar oforandrade, matta mot R)

    file: tests/test_image_job_store.cpp
    category: ours-only
    hunks: 1
    anchors: test_prune_expired_touches_only_terminals, test_eviction_only_evicts_terminal, test_job_progress_rides_the_record, test_advance_replaces_the_request
    does: kallfil for test_image_job_store.cpp; familj image_serve
      R: present, T: absent, F: absent; ankaret matt i git show R:tests/test_image_job_store.cpp (test_prune_expired_touches_only_terminals=2 forekomster; test_eviction_only_evicts_terminal=2 forekomster; test_job_progress_rides_the_record=2 forekomster; test_advance_replaces_the_request=2 forekomster)
      ankartier A (T-forekomster 0,0,0,0, R-spridning 1,1,1,1)
      referenser fran inkluderade targets: tests/cmake/image_lane_tests.cmake
      ovriga referenser fran R: docs/maintainer/image-lane.copy-set.json, docs/superpowers/plans/2026-10-21-image-heartbeat-progress.md, docs/superpowers/plans/2026-10-21-image-memory-admission.md
      genererad CMake-metadata: tests/infernix_image_job_store_test.vcxproj
      storlek 14127 bytes, 288 rader, SHA-256 0f90f7ff6135b849

    file: tests/test_media_encode.cpp
    category: ours-only
    hunks: 1
    anchors: INFERNIX_MEDIA_ZLIB_ENCODER, round_trip_pixels, round_trip_noise, round_trip
    does: kallfil for test_media_encode.cpp; familj image_serve
      R: present, T: absent, F: absent; ankaret matt i git show R:tests/test_media_encode.cpp (INFERNIX_MEDIA_ZLIB_ENCODER=1 forekomster; round_trip_pixels=4 forekomster; round_trip_noise=2 forekomster; round_trip=10 forekomster)
      ankartier A/B (T-forekomster 0,0,0,13, R-spridning 4,1,1,14)
      referenser fran inkluderade targets: tests/cmake/image_lane_tests.cmake
      ovriga referenser fran R: docs/maintainer/image-lane.copy-set.json, docs/research/2026-11-24-image-port-cheap-wins.md
      genererad CMake-metadata: tests/infernix_media_encode_test.vcxproj
      storlek 7609 bytes, 161 rader, SHA-256 f599e5471a6adc15

    file: tests/test_openai_images_schema.cpp
    category: ours-only
    hunks: 1
    anchors: test_family_owns_the_advertised_limits, test_url_response_and_artifact_id, test_n_and_response_format, test_reference_image_field
    does: kallfil for test_openai_images_schema.cpp; familj image_serve
      R: present, T: absent, F: absent; ankaret matt i git show R:tests/test_openai_images_schema.cpp (test_family_owns_the_advertised_limits=2 forekomster; test_url_response_and_artifact_id=2 forekomster; test_n_and_response_format=2 forekomster; test_reference_image_field=2 forekomster)
      ankartier A (T-forekomster 0,0,0,0, R-spridning 1,1,1,3)
      referenser fran inkluderade targets: tests/cmake/image_lane_tests.cmake
      ovriga referenser fran R: docs/maintainer/image-lane.copy-set.json, docs/superpowers/plans/2026-11-14-image-family-plugin.md, docs/superpowers/specs/2026-10-31-image-edit-canvas-aspect-design.md, docs/superpowers/specs/2026-10-31-image-edit-edits-route-design.md, docs/superpowers/specs/2026-10-31-image-edit-multi-reference-design.md
      genererad CMake-metadata: tests/infernix_openai_images_schema_test.vcxproj
      storlek 57805 bytes, 1063 rader, SHA-256 a71aaa7cb6a96ea2

    file: tests/test_prompt_enhancer.cpp
    category: ours-only
    hunks: 1
    anchors: test_the_canvas_answer_is_checked_against_what_the_request_carries, test_a_configured_but_silent_sidecar_is_still_the_documented_503, test_serve_waits_for_the_respawn_that_actually_returns_the_card, test_a_sidecar_that_keeps_the_card_does_not_pin_serve
    does: kallfil for test_prompt_enhancer.cpp; familj image_serve
      R: present, T: absent, F: absent; ankaret matt i git show R:tests/test_prompt_enhancer.cpp (test_the_canvas_answer_is_checked_against_what_the_request_carries=2 forekomster; test_a_configured_but_silent_sidecar_is_still_the_documented_503=2 forekomster; test_serve_waits_for_the_respawn_that_actually_returns_the_card=2 forekomster; test_a_sidecar_that_keeps_the_card_does_not_pin_serve=2 forekomster)
      ankartier A (T-forekomster 0,0,0,0, R-spridning 1,1,1,1)
      referenser fran inkluderade targets: tests/cmake/image_lane_tests.cmake
      ovriga referenser fran R: docs/maintainer/image-lane.copy-set.json
      genererad CMake-metadata: tests/infernix_prompt_enhancer_test.vcxproj
      storlek 20739 bytes, 394 rader, SHA-256 b2fd6071cc6582ee

    file: tools/convert/qwen_image.py
    category: ours-only
    hunks: 1
    anchors: qwen_image, qwen_image_fp8, is_qwen_image, Qwen3VLVisionPatchMerger
    does: Python-verktyg for qwen_image.py; familj image_serve
      R: present, T: absent, F: absent; ankaret matt i git show R:tools/convert/qwen_image.py (qwen_image=3 forekomster; qwen_image_fp8=1 forekomster; is_qwen_image=1 forekomster; Qwen3VLVisionPatchMerger=1 forekomster)
      ankartier A (T-forekomster 0,0,0,0, R-spridning 137,4,3,4)
      referenser fran inkluderade targets: inga i CMake (96 CMake-filer i R sokta pa filnamn och sokvag)
      ovriga referenser fran R: docs/maintainer/image-lane.copy-set.json, docs/research/2026-11-14-image-plugin-grok-review-verified.md, docs/research/2026-11-24-image-edit-port-assessment.md, src/models/qwen_image/artifact_constants.h, src/models/qwen_image/image_weights.cpp
      storlek 16183 bytes, 322 rader, SHA-256 097edd8f41eadd76

    file: tools/prompt_enhancer/pe_worker.py
    category: ours-only
    hunks: 1
    anchors: pe_worker, Qwen3_5ForConditionalGeneration, _restore_computed_buffers, _single_position_logits
    does: Python-verktyg for pe_worker.py; familj image_serve
      R: present, T: absent, F: absent; ankaret matt i git show R:tools/prompt_enhancer/pe_worker.py (pe_worker=3 forekomster; Qwen3_5ForConditionalGeneration=1 forekomster; _restore_computed_buffers=2 forekomster; _single_position_logits=3 forekomster)
      ankartier A/B (T-forekomster 0,6,0,0, R-spridning 18,7,1,1)
      referenser fran inkluderade targets: inga i CMake (96 CMake-filer i R sokta pa filnamn och sokvag)
      ovriga referenser fran R: docs/maintainer/image-lane.copy-set.json, docs/research/2026-11-14-image-plugin-grok-review-verified.md, docs/research/2026-11-29-image-lane-open-defects.md, docs/superpowers/plans/2026-11-14-image-family-plugin.md, src/serve/image_generation_service.cpp
      storlek 71059 bytes, 1258 rader, SHA-256 a8e933513862892d

## Familj: image_tests (56 filer)

    file: tests/models/qwen_image/gen_oracle_resize.py
    category: ours-only
    hunks: 1
    anchors: gen_oracle_resize, QwenImage21Pipeline, RESAMPLE, CASES
    does: Python-verktyg for gen_oracle_resize.py; familj image_tests
      R: present, T: absent, F: absent; ankaret matt i git show R:tests/models/qwen_image/gen_oracle_resize.py (gen_oracle_resize=2 forekomster; QwenImage21Pipeline=1 forekomster; RESAMPLE=3 forekomster; CASES=2 forekomster)
      ankartier A/B (T-forekomster 0,0,4,15, R-spridning 7,9,4,6)
      referenser fran inkluderade targets: tests/models/qwen_image/tests.cmake
      ovriga referenser fran R: docs/maintainer/image-lane.copy-set.json, docs/superpowers/plans/2026-10-31-image-edit-lanczos-resize.md, docs/superpowers/specs/2026-10-31-image-edit-lanczos-resize-design.md, tests/models/qwen_image/oracle_resize.json, tests/models/qwen_image/test_image_resize.cpp
      storlek 6390 bytes, 139 rader, SHA-256 21b82f0421865ebc

    file: tests/models/qwen_image/oracle_edit_template.json
    category: ours-only
    hunks: 1
    anchors: has_mm_token_type_ids, pixel_values_shape, rgb_over_white_b64, has_pixel_values
    does: JSON-data for oracle_edit_template.json; familj image_tests
      R: present, T: absent, F: absent; ankaret matt i git show R:tests/models/qwen_image/oracle_edit_template.json (has_mm_token_type_ids=1 forekomster; pixel_values_shape=1 forekomster; rgb_over_white_b64=1 forekomster; has_pixel_values=1 forekomster)
      ankartier A (T-forekomster 0,0,0,0, R-spridning 2,2,2,2)
      referenser fran inkluderade targets: tests/models/qwen_image/tests.cmake
      ovriga referenser fran R: docs/maintainer/image-lane.copy-set.json, tests/models/qwen_image/test_image_edit_template.cpp
      storlek 12719 bytes, 1120 rader, SHA-256 7c5a8fca7f5b4d88

    file: tests/models/qwen_image/oracle_resize.json
    category: ours-only
    hunks: 1
    anchors: expected_rgba_b64, input_png_b64, generated_by, reducing_gap
    does: JSON-data for oracle_resize.json; familj image_tests
      R: present, T: absent, F: absent; ankaret matt i git show R:tests/models/qwen_image/oracle_resize.json (expected_rgba_b64=1 forekomster; input_png_b64=1 forekomster; generated_by=1 forekomster; reducing_gap=1 forekomster)
      ankartier A (T-forekomster 0,0,0,0, R-spridning 3,3,5,8)
      referenser fran inkluderade targets: tests/models/qwen_image/tests.cmake
      ovriga referenser fran R: docs/maintainer/image-lane.copy-set.json, docs/superpowers/plans/2026-10-31-image-edit-lanczos-resize.md, docs/superpowers/specs/2026-10-31-image-edit-lanczos-resize-design.md, tests/models/qwen_image/gen_oracle_resize.py, tests/models/qwen_image/test_image_resize.cpp
      storlek 482520 bytes, 1 rader, SHA-256 736f751f2cbd583d

    file: tests/models/qwen_image/qwen_image_oracle_ref.h
    category: ours-only
    hunks: 1
    anchors: QwenImage21TemporalTimesteps, temporal_timesteps, zerocenter_rmsnorm, apply_rope_c64
    does: header for qwen_image_oracle_ref.h; familj image_tests
      R: present, T: absent, F: absent; ankaret matt i git show R:tests/models/qwen_image/qwen_image_oracle_ref.h (QwenImage21TemporalTimesteps=1 forekomster; temporal_timesteps=1 forekomster; zerocenter_rmsnorm=1 forekomster; apply_rope_c64=3 forekomster)
      ankartier A (T-forekomster 0,0,0,0, R-spridning 1,7,3,4)
      referenser fran inkluderade targets: inga i CMake (96 CMake-filer i R sokta pa filnamn och sokvag)
      ovriga referenser fran R: docs/maintainer/image-lane.copy-set.json, tests/models/qwen4_exp/test_image_interlude_dit_real.cpp, tests/models/qwen4_exp/test_image_interlude_dit_real.cu, tests/models/qwen4_exp/test_image_interlude_prod_real.cu, tests/models/qwen_image/test_image_block_cuda.cu
      storlek 22735 bytes, 478 rader, SHA-256 5f5748fa972423ea

    file: tests/models/qwen_image/scheduler_constants_fixture.h
    category: ours-only
    hunks: 1
    anchors: qwen_image, test_scheduler_document_holds_every_field_the_reference_checkpoint_ships, INFERNIX_SOURCE_DIR
    does: header for scheduler_constants_fixture.h; familj image_tests
      R: present, T: absent, F: absent; ankaret matt i git show R:tests/models/qwen_image/scheduler_constants_fixture.h (qwen_image=9 forekomster; test_scheduler_document_holds_every_field_the_reference_checkpoint_ships=1 forekomster; INFERNIX_SOURCE_DIR=2 forekomster)
      ankartier A/B (T-forekomster 0,0,29, R-spridning 137,2,16)
      referenser fran inkluderade targets: inga i CMake (96 CMake-filer i R sokta pa filnamn och sokvag)
      ovriga referenser fran R: docs/maintainer/image-lane.copy-set.json, tests/models/qwen_image/test_image_job_assembly.cpp, tests/models/qwen_image/test_image_schedule_grid.cpp, tests/models/qwen_image/test_image_scheduler_prod.cpp
      storlek 4113 bytes, 73 rader, SHA-256 c33e6639eca9ac0d

    file: tests/models/qwen_image/serve_probe.h
    category: ours-only
    hunks: 1
    anchors: serve_probe, test_image_stream_device_real, ServeProbe
    does: header for serve_probe.h; familj image_tests
      R: present, T: absent, F: absent; ankaret matt i git show R:tests/models/qwen_image/serve_probe.h (serve_probe=1 forekomster; test_image_stream_device_real=1 forekomster; ServeProbe=2 forekomster)
      ankartier A (T-forekomster 0,0,0, R-spridning 6,5,5)
      referenser fran inkluderade targets: tests/models/qwen_image/tests.cmake
      ovriga referenser fran R: docs/maintainer/image-lane.copy-set.json, tests/models/qwen_image/serve_probe_host.cpp, tests/models/qwen_image/test_image_edit_behavior.cu, tests/models/qwen_image/test_image_edit_pipeline_prod_cuda.cu
      storlek 1742 bytes, 31 rader, SHA-256 50fb5d340a67ccba

    file: tests/models/qwen_image/serve_probe_host.cpp
    category: ours-only
    hunks: 1
    anchors: test_image_stream_device_real, serve_state, NOMINMAX
    does: kallfil for serve_probe_host.cpp; familj image_tests
      R: present, T: absent, F: absent; ankaret matt i git show R:tests/models/qwen_image/serve_probe_host.cpp (test_image_stream_device_real=1 forekomster; serve_state=3 forekomster; NOMINMAX=2 forekomster)
      ankartier A/B (T-forekomster 0,0,34, R-spridning 5,5,17)
      referenser fran inkluderade targets: tests/models/qwen_image/tests.cmake
      ovriga referenser fran R: docs/maintainer/image-lane.copy-set.json, tests/models/qwen_image/serve_probe.h
      genererad CMake-metadata: tests/infernix_image_edit_behavior_test.vcxproj, tests/infernix_image_edit_pipeline_prod_cuda_test.vcxproj
      storlek 2062 bytes, 51 rader, SHA-256 381d4cb229e53fec

    file: tests/models/qwen_image/test_image_artifact_constants.cpp
    category: ours-only
    hunks: 1
    anchors: IMAGE_ARTIFACT_CONSTANTS_TEST, gate_schedule_is_computable, expect_scheduler_values, gate_shipped_metadata
    does: kallfil for test_image_artifact_constants.cpp; familj image_tests
      R: present, T: absent, F: absent; ankaret matt i git show R:tests/models/qwen_image/test_image_artifact_constants.cpp (IMAGE_ARTIFACT_CONSTANTS_TEST=2 forekomster; gate_schedule_is_computable=2 forekomster; expect_scheduler_values=4 forekomster; gate_shipped_metadata=2 forekomster)
      ankartier A (T-forekomster 0,0,0,0, R-spridning 1,1,1,1)
      referenser fran inkluderade targets: tests/models/qwen_image/tests.cmake
      ovriga referenser fran R: docs/maintainer/image-lane.copy-set.json, docs/maintainer/qwen-image-2-1-variables.md, tests/models/qwen_image/scheduler_constants_fixture.h, tests/models/qwen_image/test_image_pipeline_prod_cuda.cu, tests/models/qwen_image/test_image_vae_topology.cpp
      genererad CMake-metadata: tests/infernix_image_artifact_constants_test.vcxproj
      storlek 35200 bytes, 661 rader, SHA-256 1d98558787bb0bec

    file: tests/models/qwen_image/test_image_block.cpp
    category: ours-only
    hunks: 1
    anchors: blk0_img_mlp_gate_layer_weight, first_true_index, read_all_bytes, rmsnorm_head
    does: kallfil for test_image_block.cpp; familj image_tests
      R: present, T: absent, F: absent; ankaret matt i git show R:tests/models/qwen_image/test_image_block.cpp (blk0_img_mlp_gate_layer_weight=1 forekomster; first_true_index=2 forekomster; read_all_bytes=2 forekomster; rmsnorm_head=3 forekomster)
      ankartier A (T-forekomster 0,0,0,0, R-spridning 5,1,1,7)
      referenser fran inkluderade targets: tests/models/qwen_image/tests.cmake
      ovriga referenser fran R: docs/maintainer/image-lane.copy-set.json, tests/models/qwen_image/test_image_forward.cpp
      genererad CMake-metadata: tests/infernix_image_block_test.vcxproj
      storlek 21113 bytes, 457 rader, SHA-256 49a405dcb51a01c3

    file: tests/models/qwen_image/test_image_block_cuda.cu
    category: ours-only
    hunks: 1
    anchors: blk0_img_mlp_gate_layer_weight, host_block_stages, k_rmsnorm_head, k_select_scale
    does: CUDA-kalla for test_image_block_cuda.cu; familj image_tests
      R: present, T: absent, F: absent; ankaret matt i git show R:tests/models/qwen_image/test_image_block_cuda.cu (blk0_img_mlp_gate_layer_weight=1 forekomster; host_block_stages=2 forekomster; k_rmsnorm_head=3 forekomster; k_select_scale=3 forekomster)
      ankartier A (T-forekomster 0,0,0,0, R-spridning 5,3,1,1)
      referenser fran inkluderade targets: tests/models/qwen_image/tests.cmake
      ovriga referenser fran R: docs/maintainer/image-lane.copy-set.json, tests/models/qwen_image/test_image_block_prod_cuda.cu
      genererad CMake-metadata: tests/infernix_image_block_cuda_test.vcxproj
      storlek 22227 bytes, 430 rader, SHA-256 249e71f82aa6cef6

    file: tests/models/qwen_image/test_image_block_fp8_prod_cuda.cu
    category: ours-only
    hunks: 1
    anchors: blk0_img_mlp_gate_layer_weight, host_block_stages, HostStages, from_bf16
    does: CUDA-kalla for test_image_block_fp8_prod_cuda.cu; familj image_tests
      R: present, T: absent, F: absent; ankaret matt i git show R:tests/models/qwen_image/test_image_block_fp8_prod_cuda.cu (blk0_img_mlp_gate_layer_weight=1 forekomster; host_block_stages=2 forekomster; HostStages=3 forekomster; from_bf16=4 forekomster)
      ankartier A/B (T-forekomster 0,0,0,3, R-spridning 5,3,4,25)
      referenser fran inkluderade targets: tests/models/qwen_image/tests.cmake
      ovriga referenser fran R: docs/maintainer/image-lane.copy-set.json, tests/models/qwen_image/test_image_depth_fp8_prod_cuda.cu
      genererad CMake-metadata: tests/infernix_image_block_fp8_prod_cuda_test.vcxproj
      storlek 25076 bytes, 478 rader, SHA-256 46a0bc8665f20bcf

    file: tests/models/qwen_image/test_image_block_prod_cuda.cu
    category: ours-only
    hunks: 1
    anchors: blk0_img_mlp_gate_layer_weight, host_block_stages, HostStages, from_bf16
    does: CUDA-kalla for test_image_block_prod_cuda.cu; familj image_tests
      R: present, T: absent, F: absent; ankaret matt i git show R:tests/models/qwen_image/test_image_block_prod_cuda.cu (blk0_img_mlp_gate_layer_weight=1 forekomster; host_block_stages=2 forekomster; HostStages=3 forekomster; from_bf16=3 forekomster)
      ankartier A/B (T-forekomster 0,0,0,3, R-spridning 5,3,4,25)
      referenser fran inkluderade targets: tests/models/qwen_image/tests.cmake
      ovriga referenser fran R: docs/maintainer/image-lane.copy-set.json, tests/models/qwen_image/test_image_block_fp8_prod_cuda.cu
      genererad CMake-metadata: tests/infernix_image_block_prod_cuda_test.vcxproj
      storlek 19881 bytes, 410 rader, SHA-256 5eb3bb159253facf

    file: tests/models/qwen_image/test_image_budget_host.cpp
    category: ours-only
    hunks: 1
    anchors: test_image_depth_fp8_prod_cuda, one_block_weight_bytes, fp8_weight_bytes
    does: kallfil for test_image_budget_host.cpp; familj image_tests
      R: present, T: absent, F: absent; ankaret matt i git show R:tests/models/qwen_image/test_image_budget_host.cpp (test_image_depth_fp8_prod_cuda=1 forekomster; one_block_weight_bytes=5 forekomster; fp8_weight_bytes=4 forekomster)
      ankartier A/B (T-forekomster 0,0,0, R-spridning 3,1,1)
      fjarte ankaret shared_bytes struket 2026-12-29 mot bas windows-2026.12.29: 3945b5437 bar token 0 gangare i filen (matt med git grep -c --fixed-strings shared_bytes 3945b5437 -- tests/models/qwen_image/test_image_budget_host.cpp), R bar den 2 gangare. Filen ar omskriven i denna omgangen (hos oss 14945 bytes, 244 rader, SHA-256 11fd1ad129346049) och det token som tog over budgetfora ar image_block_bytes (6 forekomster hos oss, T-spridning 0, R-spridning 17); raden behaller tre ankare, och de tre ar matta i R:s blob och i 3945b5437
      referenser fran inkluderade targets: tests/models/qwen_image/tests.cmake
      ovriga referenser fran R: docs/maintainer/image-lane.copy-set.json
      genererad CMake-metadata: tests/infernix_image_budget_host_test.vcxproj
      storlek 5421 bytes, 101 rader, SHA-256 10fe09d459d9315a

    file: tests/models/qwen_image/test_image_depth_fp8_prod_cuda.cu
    category: ours-only
    hunks: 1
    anchors: test_image_block_fp8_prod_cuda, run_block_fp8, from_bf16, BWeights
    does: CUDA-kalla for test_image_depth_fp8_prod_cuda.cu; familj image_tests
      R: present, T: absent, F: absent; ankaret matt i git show R:tests/models/qwen_image/test_image_depth_fp8_prod_cuda.cu (test_image_block_fp8_prod_cuda=2 forekomster; run_block_fp8=3 forekomster; from_bf16=4 forekomster; BWeights=3 forekomster)
      ankartier A/B (T-forekomster 0,0,3,0, R-spridning 3,1,25,1)
      referenser fran inkluderade targets: tests/models/qwen_image/tests.cmake
      ovriga referenser fran R: docs/maintainer/image-lane.copy-set.json, tests/models/qwen_image/test_image_budget_host.cpp
      genererad CMake-metadata: tests/infernix_image_depth_fp8_prod_cuda_test.vcxproj
      storlek 20181 bytes, 405 rader, SHA-256 16c45c9ac6e1f368

    file: tests/models/qwen_image/test_image_dit_toplevel_prod_cuda.cu
    category: ours-only
    hunks: 1
    anchors: toplevel_time_text_embed_timestep_embedder_linear_1_weight, from_bf16, BfWeight, bits_of
    does: CUDA-kalla for test_image_dit_toplevel_prod_cuda.cu; familj image_tests
      R: present, T: absent, F: absent; ankaret matt i git show R:tests/models/qwen_image/test_image_dit_toplevel_prod_cuda.cu (toplevel_time_text_embed_timestep_embedder_linear_1_weight=1 forekomster; from_bf16=3 forekomster; BfWeight=13 forekomster; bits_of=3 forekomster)
      ankartier A/B (T-forekomster 0,3,0,4, R-spridning 5,25,5,22)
      referenser fran inkluderade targets: tests/models/qwen_image/tests.cmake
      ovriga referenser fran R: docs/maintainer/image-lane.copy-set.json
      genererad CMake-metadata: tests/infernix_image_toplevel_prod_cuda_test.vcxproj
      storlek 17114 bytes, 360 rader, SHA-256 8832f5466c2e10f5

    file: tests/models/qwen_image/test_image_dit_weights.cpp
    category: ours-only
    hunks: 1
    anchors: qwen_image, require_throws, object_format, object_bytes
    does: kallfil for test_image_dit_weights.cpp; familj image_tests
      R: present, T: absent, F: absent; ankaret matt i git show R:tests/models/qwen_image/test_image_dit_weights.cpp (qwen_image=3 forekomster; require_throws=5 forekomster; object_format=2 forekomster; object_bytes=6 forekomster)
      ankartier A/B (T-forekomster 0,2,1,11, R-spridning 137,3,1,29)
      referenser fran inkluderade targets: tests/models/qwen_image/tests.cmake
      ovriga referenser fran R: docs/maintainer/image-lane.copy-set.json, docs/superpowers/specs/2026-10-31-image-edit-mrope-from-config-design.md, tests/models/qwen_image/test_image_resident_ledger.cpp, tests/test_image_device_need.cpp
      genererad CMake-metadata: tests/infernix_image_dit_weights_test.vcxproj
      storlek 11638 bytes, 201 rader, SHA-256 3f359cb0fbc8e36f

    file: tests/models/qwen_image/test_image_edit_behavior.cu
    category: ours-only
    hunks: 1
    anchors: qwen_image, ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789, fixture_planes_with_mark, mean_byte_in_disc
    does: CUDA-kalla for test_image_edit_behavior.cu; familj image_tests
      R: present, T: absent, F: absent; ankaret matt i git show R:tests/models/qwen_image/test_image_edit_behavior.cu (qwen_image=10 forekomster; ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789=1 forekomster; fixture_planes_with_mark=2 forekomster; mean_byte_in_disc=4 forekomster)
      ankartier A/B (T-forekomster 0,7,0,0, R-spridning 137,6,1,1)
      referenser fran inkluderade targets: tests/models/qwen_image/tests.cmake
      ovriga referenser fran R: docs/maintainer/image-lane.copy-set.json, docs/serving.md, docs/superpowers/specs/2026-10-31-image-edit-lanczos-resize-design.md, docs/superpowers/specs/2026-10-31-image-edit-multi-reference-design.md, docs/superpowers/specs/2026-10-31-image-edit-operating-point-design.md
      genererad CMake-metadata: tests/infernix_image_edit_behavior_test.vcxproj
      storlek 47104 bytes, 834 rader, SHA-256 e4b315af3525de0f

    file: tests/models/qwen_image/test_image_edit_pipeline_prod_cuda.cu
    category: ours-only
    hunks: 1
    anchors: qwen_image, test_image_pipeline_prod_cuda, require_finite, diff_sq_rows
    does: CUDA-kalla for test_image_edit_pipeline_prod_cuda.cu; familj image_tests
      R: present, T: absent, F: absent; ankaret matt i git show R:tests/models/qwen_image/test_image_edit_pipeline_prod_cuda.cu (qwen_image=9 forekomster; test_image_pipeline_prod_cuda=1 forekomster; require_finite=10 forekomster; diff_sq_rows=6 forekomster)
      ankartier A/B (T-forekomster 0,0,4,0, R-spridning 137,5,5,1)
      referenser fran inkluderade targets: tests/models/qwen_image/tests.cmake
      ovriga referenser fran R: docs/maintainer/image-lane.copy-set.json
      genererad CMake-metadata: tests/infernix_image_edit_pipeline_prod_cuda_test.vcxproj
      storlek 63689 bytes, 982 rader, SHA-256 5aaf28d554beaaf8

    file: tests/models/qwen_image/test_image_edit_prompt_cuda.cu
    category: ours-only
    hunks: 1
    anchors: qwen_image, INFERNIX_IMAGE_ORACLE_VISION_F32, gate_class, diff_sq
    does: CUDA-kalla for test_image_edit_prompt_cuda.cu; familj image_tests
      R: present, T: absent, F: absent; ankaret matt i git show R:tests/models/qwen_image/test_image_edit_prompt_cuda.cu (qwen_image=8 forekomster; INFERNIX_IMAGE_ORACLE_VISION_F32=2 forekomster; gate_class=9 forekomster; diff_sq=18 forekomster)
      ankartier A (T-forekomster 0,0,0,0, R-spridning 137,3,2,3)
      referenser fran inkluderade targets: tests/models/qwen_image/tests.cmake
      ovriga referenser fran R: docs/maintainer/image-lane.copy-set.json, tests/models/qwen_image/test_image_edit_pipeline_prod_cuda.cu
      genererad CMake-metadata: tests/infernix_image_edit_prompt_cuda_test.vcxproj
      storlek 61300 bytes, 885 rader, SHA-256 4e0c1875ad9f4407

    file: tests/models/qwen_image/test_image_edit_template.cpp
    category: ours-only
    hunks: 1
    anchors: make_tower_prompt_renderer, INFERNIX_SOURCE_DIR, decode_vector, read_file
    does: kallfil for test_image_edit_template.cpp; familj image_tests
      R: present, T: absent, F: absent; ankaret matt i git show R:tests/models/qwen_image/test_image_edit_template.cpp (make_tower_prompt_renderer=1 forekomster; INFERNIX_SOURCE_DIR=3 forekomster; decode_vector=5 forekomster; read_file=5 forekomster)
      ankartier A/B (T-forekomster 0,29,0,38, R-spridning 9,16,1,18)
      referenser fran inkluderade targets: tests/models/qwen_image/tests.cmake
      ovriga referenser fran R: docs/maintainer/image-integration-points.md, docs/maintainer/image-lane.copy-set.json
      genererad CMake-metadata: tests/infernix_image_edit_template_test.vcxproj
      storlek 22122 bytes, 395 rader, SHA-256 c6265d0b80ac5260

    file: tests/models/qwen_image/test_image_embed_gather.cpp
    category: ours-only
    hunks: 1
    anchors: INFERNIX_IMAGE_TEXT_ENCODER_ST, parse_embed_slice, f32_to_bf16_bits, gate_synthetic
    does: kallfil for test_image_embed_gather.cpp; familj image_tests
      R: present, T: absent, F: absent; ankaret matt i git show R:tests/models/qwen_image/test_image_embed_gather.cpp (INFERNIX_IMAGE_TEXT_ENCODER_ST=3 forekomster; parse_embed_slice=2 forekomster; f32_to_bf16_bits=2 forekomster; gate_synthetic=2 forekomster)
      ankartier A (T-forekomster 0,0,0,0, R-spridning 2,1,1,3)
      referenser fran inkluderade targets: tests/models/qwen_image/tests.cmake
      ovriga referenser fran R: docs/maintainer/image-lane.copy-set.json
      genererad CMake-metadata: tests/infernix_image_embed_gather_test.vcxproj
      storlek 13681 bytes, 266 rader, SHA-256 ec0b9b25da5e34f6

    file: tests/models/qwen_image/test_image_forward.cpp
    category: ours-only
    hunks: 1
    anchors: toplevel_time_text_embed_timestep_embedder_linear_1_weight
    does: kallfil for test_image_forward.cpp; familj image_tests
      R: present, T: absent, F: absent; ankaret matt i git show R:tests/models/qwen_image/test_image_forward.cpp (toplevel_time_text_embed_timestep_embedder_linear_1_weight=1 forekomster)
      ankartier A (T-forekomster 0, R-spridning 5)
      referenser fran inkluderade targets: tests/models/qwen_image/tests.cmake
      ovriga referenser fran R: docs/maintainer/image-lane.copy-set.json
      genererad CMake-metadata: tests/infernix_image_forward_test.vcxproj
      storlek 9881 bytes, 201 rader, SHA-256 e7e384eaa6d7ce26

    file: tests/models/qwen_image/test_image_gemm_cuda.cu
    category: ours-only
    hunks: 1
    anchors: tensors_toplevel_weights, matmul_xwt_kernel
    does: CUDA-kalla for test_image_gemm_cuda.cu; familj image_tests
      R: present, T: absent, F: absent; ankaret matt i git show R:tests/models/qwen_image/test_image_gemm_cuda.cu (tensors_toplevel_weights=1 forekomster; matmul_xwt_kernel=2 forekomster)
      ankartier A (T-forekomster 0,0, R-spridning 6,1)
      referenser fran inkluderade targets: tests/models/qwen_image/tests.cmake
      ovriga referenser fran R: docs/maintainer/image-lane.copy-set.json
      genererad CMake-metadata: tests/infernix_image_gemm_cuda_test.vcxproj
      storlek 4634 bytes, 106 rader, SHA-256 700b6917f06f5da4

    file: tests/models/qwen_image/test_image_img_mask.cpp
    category: ours-only
    hunks: 1
    anchors: INFERNIX_IMAGE_ORACLE, gate_synthetic, file_exists, gate_oracle
    does: kallfil for test_image_img_mask.cpp; familj image_tests
      R: present, T: absent, F: absent; ankaret matt i git show R:tests/models/qwen_image/test_image_img_mask.cpp (INFERNIX_IMAGE_ORACLE=3 forekomster; gate_synthetic=2 forekomster; file_exists=2 forekomster; gate_oracle=2 forekomster)
      ankartier A/B (T-forekomster 0,0,1,1, R-spridning 44,3,4,4)
      referenser fran inkluderade targets: tests/models/qwen_image/tests.cmake
      ovriga referenser fran R: docs/maintainer/image-lane.copy-set.json
      genererad CMake-metadata: tests/infernix_image_img_mask_test.vcxproj
      storlek 9106 bytes, 179 rader, SHA-256 f0adef58a91715db

    file: tests/models/qwen_image/test_image_job_assembly.cpp
    category: ours-only
    hunks: 1
    anchors: qwen_image, infernix_image_artifact_constants_test, gate_text_len, one_case
    does: kallfil for test_image_job_assembly.cpp; familj image_tests
      R: present, T: absent, F: absent; ankaret matt i git show R:tests/models/qwen_image/test_image_job_assembly.cpp (qwen_image=9 forekomster; infernix_image_artifact_constants_test=1 forekomster; gate_text_len=2 forekomster; one_case=2 forekomster)
      ankartier A (T-forekomster 0,0,0,0, R-spridning 137,5,1,1)
      referenser fran inkluderade targets: tests/models/qwen_image/tests.cmake
      ovriga referenser fran R: docs/maintainer/image-lane.copy-set.json
      genererad CMake-metadata: tests/infernix_image_job_assembly_test.vcxproj
      storlek 11500 bytes, 195 rader, SHA-256 f4077c2a416b5a5c

    file: tests/models/qwen_image/test_image_load.cpp
    category: ours-only
    hunks: 1
    anchors: check_fp8_row_scale, read_bf16_word, e4m3_to_f32
    does: kallfil for test_image_load.cpp; familj image_tests
      R: present, T: absent, F: absent; ankaret matt i git show R:tests/models/qwen_image/test_image_load.cpp (check_fp8_row_scale=2 forekomster; read_bf16_word=2 forekomster; e4m3_to_f32=2 forekomster)
      ankartier A (T-forekomster 0,0,0, R-spridning 1,1,1)
      referenser fran inkluderade targets: tests/models/qwen_image/tests.cmake
      ovriga referenser fran R: docs/maintainer/image-lane.copy-set.json
      genererad CMake-metadata: tests/infernix_image_load_test.vcxproj
      storlek 6911 bytes, 159 rader, SHA-256 3abc5c3eec6bc936

    file: tests/models/qwen_image/test_image_need_ledger_real.cu
    category: ours-only
    hunks: 1
    anchors: qwen_image, test_the_cert_device_scopes_print_their_billed_terms, Transition, zero_bits
    does: CUDA-kalla for test_image_need_ledger_real.cu; familj image_tests
      R: present, T: absent, F: absent; ankaret matt i git show R:tests/models/qwen_image/test_image_need_ledger_real.cu (qwen_image=17 forekomster; test_the_cert_device_scopes_print_their_billed_terms=1 forekomster; Transition=3 forekomster; zero_bits=18 forekomster)
      ankartier A/B (T-forekomster 0,0,15,0, R-spridning 137,2,15,1)
      referenser fran inkluderade targets: tests/models/qwen_image/tests.cmake
      ovriga referenser fran R: docs/maintainer/image-lane.copy-set.json, docs/maintainer/qwen-image-2-1-variables.md, docs/research/2026-11-29-image-lane-open-defects.md, docs/superpowers/plans/2026-10-21-image-memory-admission.md, docs/superpowers/plans/2026-11-14-image-family-plugin.md
      genererad CMake-metadata: tests/infernix_image_need_ledger_real_test.vcxproj
      storlek 102346 bytes, 1372 rader, SHA-256 84272aabb1f07be4

    file: tests/models/qwen_image/test_image_noise.cpp
    category: ours-only
    hunks: 1
    anchors: infernix_qwen_image
    does: kallfil for test_image_noise.cpp; familj image_tests
      R: present, T: absent, F: absent; ankaret matt i git show R:tests/models/qwen_image/test_image_noise.cpp (infernix_qwen_image=1 forekomster)
      ankartier A (T-forekomster 0, R-spridning 20)
      referenser fran inkluderade targets: tests/models/qwen_image/tests.cmake
      ovriga referenser fran R: docs/maintainer/image-lane.copy-set.json
      genererad CMake-metadata: tests/infernix_image_noise_test.vcxproj
      storlek 3364 bytes, 82 rader, SHA-256 f6b0080eef602e3c

    file: tests/models/qwen_image/test_image_pipeline_gate.cu
    category: ours-only
    hunks: 1
    anchors: qwen_image, infernix_qwen_image_runtime, require_eq
    does: CUDA-kalla for test_image_pipeline_gate.cu; familj image_tests
      R: present, T: absent, F: absent; ankaret matt i git show R:tests/models/qwen_image/test_image_pipeline_gate.cu (qwen_image=4 forekomster; infernix_qwen_image_runtime=1 forekomster; require_eq=8 forekomster)
      ankartier A (T-forekomster 0,0,0, R-spridning 137,12,3)
      referenser fran inkluderade targets: tests/models/qwen_image/tests.cmake
      ovriga referenser fran R: docs/maintainer/image-lane.copy-set.json, docs/superpowers/plans/2026-10-21-image-memory-admission.md
      genererad CMake-metadata: tests/infernix_image_pipeline_gate_test.vcxproj
      storlek 7000 bytes, 126 rader, SHA-256 920a212dbd87dc54

    file: tests/models/qwen_image/test_image_pipeline_prod_cuda.cu
    category: ours-only
    hunks: 1
    anchors: toplevel_time_text_embed_timestep_embedder_linear_1_weight, transpose_u16_kernel, from_bf16, BfWeight
    does: CUDA-kalla for test_image_pipeline_prod_cuda.cu; familj image_tests
      R: present, T: absent, F: absent; ankaret matt i git show R:tests/models/qwen_image/test_image_pipeline_prod_cuda.cu (toplevel_time_text_embed_timestep_embedder_linear_1_weight=1 forekomster; transpose_u16_kernel=2 forekomster; from_bf16=3 forekomster; BfWeight=21 forekomster)
      ankartier A/B (T-forekomster 0,0,3,0, R-spridning 5,4,25,5)
      referenser fran inkluderade targets: tests/models/qwen_image/tests.cmake
      ovriga referenser fran R: docs/maintainer/image-lane.copy-set.json, tests/models/qwen4_exp/test_image_interlude_dit_real.cpp, tests/models/qwen4_exp/test_image_interlude_dit_real.cu, tests/models/qwen_image/test_image_edit_pipeline_prod_cuda.cu
      genererad CMake-metadata: tests/infernix_image_pipeline_prod_cuda_test.vcxproj
      storlek 66010 bytes, 1120 rader, SHA-256 428fcc0fc5c61464

    file: tests/models/qwen_image/test_image_resident_ledger.cpp
    category: ours-only
    hunks: 1
    anchors: qwen_image, test_resident_ledger_is_additive, require_nonzero, bf16_bytes
    does: kallfil for test_image_resident_ledger.cpp; familj image_tests
      R: present, T: absent, F: absent; ankaret matt i git show R:tests/models/qwen_image/test_image_resident_ledger.cpp (qwen_image=8 forekomster; test_resident_ledger_is_additive=1 forekomster; require_nonzero=9 forekomster; bf16_bytes=7 forekomster)
      ankartier A/B (T-forekomster 0,0,0,3, R-spridning 137,3,1,4)
      referenser fran inkluderade targets: tests/models/qwen_image/tests.cmake
      ovriga referenser fran R: docs/maintainer/image-lane.copy-set.json, docs/superpowers/plans/2026-11-29-image-need-ledger.md, src/models/qwen_image/image_device_need.h, src/models/qwen_image/image_weights.cpp, src/models/qwen_image/image_weights.h
      genererad CMake-metadata: tests/infernix_image_resident_ledger_test.vcxproj
      storlek 29522 bytes, 412 rader, SHA-256 7eff72ac729e5927

    file: tests/models/qwen_image/test_image_resize.cpp
    category: ours-only
    hunks: 1
    anchors: resize_rgba_pil_lanczos, INFERNIX_SOURCE_DIR, first_mismatch, naive_bilinear
    does: kallfil for test_image_resize.cpp; familj image_tests
      R: present, T: absent, F: absent; ankaret matt i git show R:tests/models/qwen_image/test_image_resize.cpp (resize_rgba_pil_lanczos=1 forekomster; INFERNIX_SOURCE_DIR=3 forekomster; first_mismatch=3 forekomster; naive_bilinear=2 forekomster)
      ankartier A/B (T-forekomster 0,29,1,0, R-spridning 5,16,1,1)
      referenser fran inkluderade targets: tests/models/qwen_image/tests.cmake
      ovriga referenser fran R: docs/maintainer/image-lane.copy-set.json, docs/superpowers/plans/2026-10-31-image-edit-lanczos-resize.md, docs/superpowers/specs/2026-10-31-image-edit-lanczos-resize-design.md, docs/superpowers/specs/2026-10-31-image-edit-qwen21-parity-roadmap.md, tests/models/qwen_image/gen_oracle_resize.py
      genererad CMake-metadata: tests/infernix_image_resize_test.vcxproj
      storlek 7686 bytes, 180 rader, SHA-256 81c247a28d4a1b66

    file: tests/models/qwen_image/test_image_rope_prod.cpp
    category: ours-only
    hunks: 1
    anchors: infernix_image_artifact_constants_test, read_npy_f32, file_exists, gate_anchor
    does: kallfil for test_image_rope_prod.cpp; familj image_tests
      R: present, T: absent, F: absent; ankaret matt i git show R:tests/models/qwen_image/test_image_rope_prod.cpp (infernix_image_artifact_constants_test=2 forekomster; read_npy_f32=2 forekomster; file_exists=2 forekomster; gate_anchor=3 forekomster)
      ankartier A/B (T-forekomster 0,0,1,0, R-spridning 5,1,4,1)
      referenser fran inkluderade targets: tests/models/qwen_image/tests.cmake
      ovriga referenser fran R: docs/maintainer/image-lane.copy-set.json
      genererad CMake-metadata: tests/infernix_image_rope_prod_test.vcxproj
      storlek 13056 bytes, 222 rader, SHA-256 93851d26e3b34513

    file: tests/models/qwen_image/test_image_schedule_grid.cpp
    category: ours-only
    hunks: 1
    anchors: scheduler_constants_from_artifact
    does: kallfil for test_image_schedule_grid.cpp; familj image_tests
      R: present, T: absent, F: absent; ankaret matt i git show R:tests/models/qwen_image/test_image_schedule_grid.cpp (scheduler_constants_from_artifact=1 forekomster)
      ankartier A (T-forekomster 0, R-spridning 4)
      referenser fran inkluderade targets: tests/models/qwen_image/tests.cmake
      ovriga referenser fran R: docs/maintainer/image-lane.copy-set.json
      genererad CMake-metadata: tests/infernix_image_schedule_grid_test.vcxproj
      storlek 7206 bytes, 146 rader, SHA-256 62538bbd1fab00dd

    file: tests/models/qwen_image/test_image_scheduler.cpp
    category: ours-only
    hunks: 1
    anchors: FlowMatchEulerDiscreteScheduler
    does: kallfil for test_image_scheduler.cpp; familj image_tests
      R: present, T: absent, F: absent; ankaret matt i git show R:tests/models/qwen_image/test_image_scheduler.cpp (FlowMatchEulerDiscreteScheduler=1 forekomster)
      ankartier A (T-forekomster 0, R-spridning 6)
      referenser fran inkluderade targets: tests/models/qwen_image/tests.cmake
      ovriga referenser fran R: docs/maintainer/image-lane.copy-set.json
      genererad CMake-metadata: tests/infernix_image_scheduler_test.vcxproj
      storlek 6020 bytes, 114 rader, SHA-256 9310402c8cba1550

    file: tests/models/qwen_image/test_image_scheduler_prod.cpp
    category: ours-only
    hunks: 1
    anchors: scheduler_constants_from_artifact
    does: kallfil for test_image_scheduler_prod.cpp; familj image_tests
      R: present, T: absent, F: absent; ankaret matt i git show R:tests/models/qwen_image/test_image_scheduler_prod.cpp (scheduler_constants_from_artifact=1 forekomster)
      ankartier A (T-forekomster 0, R-spridning 4)
      referenser fran inkluderade targets: tests/models/qwen_image/tests.cmake
      ovriga referenser fran R: docs/maintainer/image-lane.copy-set.json
      genererad CMake-metadata: tests/infernix_image_scheduler_prod_test.vcxproj
      storlek 4042 bytes, 86 rader, SHA-256 541d135a77a52d72

    file: tests/models/qwen_image/test_image_stream_arena.cpp
    category: ours-only
    hunks: 1
    anchors: cudaErrorInsufficientDriver, check_row_scale_planes
    does: kallfil for test_image_stream_arena.cpp; familj image_tests
      R: present, T: absent, F: absent; ankaret matt i git show R:tests/models/qwen_image/test_image_stream_arena.cpp (cudaErrorInsufficientDriver=1 forekomster; check_row_scale_planes=2 forekomster)
      ankartier A/B (T-forekomster 13,0, R-spridning 13,2)
      referenser fran inkluderade targets: tests/models/qwen_image/tests.cmake
      ovriga referenser fran R: docs/maintainer/image-lane.copy-set.json
      genererad CMake-metadata: tests/infernix_image_stream_arena_test.vcxproj
      storlek 8194 bytes, 157 rader, SHA-256 8365e98b2bfb05e9

    file: tests/models/qwen_image/test_image_stream_device_real.cpp
    category: ours-only
    hunks: 1
    anchors: cudaMemPoolAttrReleaseThreshold, write_release_threshold, current_device_or_fail, read_release_threshold
    does: kallfil for test_image_stream_device_real.cpp; familj image_tests
      R: present, T: absent, F: absent; ankaret matt i git show R:tests/models/qwen_image/test_image_stream_device_real.cpp (cudaMemPoolAttrReleaseThreshold=4 forekomster; write_release_threshold=2 forekomster; current_device_or_fail=9 forekomster; read_release_threshold=7 forekomster)
      ankartier A (T-forekomster 0,0,0,0, R-spridning 2,1,1,1)
      referenser fran inkluderade targets: tests/models/qwen_image/tests.cmake
      ovriga referenser fran R: docs/maintainer/image-lane.copy-set.json, tests/models/qwen_image/serve_probe.h, tests/models/qwen_image/serve_probe_host.cpp
      genererad CMake-metadata: tests/infernix_image_stream_device_real_test.vcxproj
      storlek 32998 bytes, 585 rader, SHA-256 b825ed17067e1353

    file: tests/models/qwen_image/test_image_stream_host.cpp
    category: ours-only
    hunks: 1
    anchors: check_row_scale_planes
    does: kallfil for test_image_stream_host.cpp; familj image_tests
      R: present, T: absent, F: absent; ankaret matt i git show R:tests/models/qwen_image/test_image_stream_host.cpp (check_row_scale_planes=2 forekomster)
      ankartier A (T-forekomster 0, R-spridning 2)
      referenser fran inkluderade targets: tests/models/qwen_image/tests.cmake
      ovriga referenser fran R: docs/maintainer/image-lane.copy-set.json
      genererad CMake-metadata: tests/infernix_image_stream_host_test.vcxproj
      storlek 6567 bytes, 134 rader, SHA-256 772f78a6bd460dc3

    file: tests/models/qwen_image/test_image_text_embeds.cpp
    category: ours-only
    hunks: 1
    anchors: infernix_image_texttower_prod_cuda_test, gate_synthetic, gate_oracle, read_file
    does: kallfil for test_image_text_embeds.cpp; familj image_tests
      R: present, T: absent, F: absent; ankaret matt i git show R:tests/models/qwen_image/test_image_text_embeds.cpp (infernix_image_texttower_prod_cuda_test=1 forekomster; gate_synthetic=2 forekomster; gate_oracle=2 forekomster; read_file=3 forekomster)
      ankartier A/B (T-forekomster 0,0,1,38, R-spridning 4,3,4,18)
      referenser fran inkluderade targets: tests/models/qwen_image/tests.cmake
      ovriga referenser fran R: docs/maintainer/image-lane.copy-set.json, tests/models/qwen_image/test_image_embed_gather.cpp
      genererad CMake-metadata: tests/infernix_image_text_embeds_test.vcxproj
      storlek 12353 bytes, 239 rader, SHA-256 3d070b805e4fa607

    file: tests/models/qwen_image/test_image_texttower_prod_cuda.cu
    category: ours-only
    hunks: 1
    anchors: Qwen3VLForConditionalGeneration, replicate_kv, rmsnorm_rows, f32_of_bits
    does: CUDA-kalla for test_image_texttower_prod_cuda.cu; familj image_tests
      R: present, T: absent, F: absent; ankaret matt i git show R:tests/models/qwen_image/test_image_texttower_prod_cuda.cu (Qwen3VLForConditionalGeneration=1 forekomster; replicate_kv=3 forekomster; rmsnorm_rows=3 forekomster; f32_of_bits=8 forekomster)
      ankartier A/B (T-forekomster 1,0,1,1, R-spridning 2,2,3,1)
      referenser fran inkluderade targets: tests/models/qwen_image/tests.cmake
      ovriga referenser fran R: docs/maintainer/image-lane.copy-set.json, docs/maintainer/qwen-image-2-1-variables.md, src/models/qwen_image/text_tower.h, tests/models/qwen_image/test_image_edit_prompt_cuda.cu, tests/models/qwen_image/test_image_tower_tokenize.cpp
      genererad CMake-metadata: tests/infernix_image_texttower_prod_cuda_test.vcxproj
      storlek 26225 bytes, 526 rader, SHA-256 5c6e8b23d538840e

    file: tests/models/qwen_image/test_image_tower_prompt.cpp
    category: ours-only
    hunks: 1
    anchors: make_tower_prompt_renderer, read_int64_npy, read_file, gate_one
    does: kallfil for test_image_tower_prompt.cpp; familj image_tests
      R: present, T: absent, F: absent; ankaret matt i git show R:tests/models/qwen_image/test_image_tower_prompt.cpp (make_tower_prompt_renderer=1 forekomster; read_int64_npy=2 forekomster; read_file=3 forekomster; gate_one=3 forekomster)
      ankartier A/B (T-forekomster 0,0,38,0, R-spridning 9,2,18,2)
      referenser fran inkluderade targets: tests/models/qwen_image/tests.cmake
      ovriga referenser fran R: docs/maintainer/image-lane.copy-set.json
      genererad CMake-metadata: tests/infernix_image_tower_prompt_test.vcxproj
      storlek 7090 bytes, 145 rader, SHA-256 aface1fdb072baa2

    file: tests/models/qwen_image/test_image_tower_provider_real.cu
    category: ours-only
    hunks: 1
    anchors: make_tower_prompt_embeds_provider, decode_bf16_vector, decode_fp8_linear, gather_embed_x0
    does: CUDA-kalla for test_image_tower_provider_real.cu; familj image_tests
      R: present, T: absent, F: absent; ankaret matt i git show R:tests/models/qwen_image/test_image_tower_provider_real.cu (make_tower_prompt_embeds_provider=2 forekomster; decode_bf16_vector=5 forekomster; decode_fp8_linear=8 forekomster; gather_embed_x0=2 forekomster)
      ankartier A (T-forekomster 0,0,0,0, R-spridning 7,1,1,1)
      referenser fran inkluderade targets: tests/models/qwen_image/tests.cmake
      ovriga referenser fran R: docs/maintainer/image-lane.copy-set.json
      genererad CMake-metadata: tests/infernix_image_tower_provider_real_test.vcxproj
      storlek 26343 bytes, 481 rader, SHA-256 6a0230d81ae145c2

    file: tests/models/qwen_image/test_image_tower_tokenize.cpp
    category: ours-only
    hunks: 1
    anchors: test_image_texttower_prod_cuda, read_int64_npy, read_file, gate_one
    does: kallfil for test_image_tower_tokenize.cpp; familj image_tests
      R: present, T: absent, F: absent; ankaret matt i git show R:tests/models/qwen_image/test_image_tower_tokenize.cpp (test_image_texttower_prod_cuda=1 forekomster; read_int64_npy=2 forekomster; read_file=5 forekomster; gate_one=3 forekomster)
      ankartier A/B (T-forekomster 0,0,38,0, R-spridning 6,2,18,2)
      referenser fran inkluderade targets: tests/models/qwen_image/tests.cmake
      ovriga referenser fran R: docs/maintainer/image-integration-points.md, docs/maintainer/image-lane.copy-set.json
      genererad CMake-metadata: tests/infernix_image_tower_tokenize_test.vcxproj
      storlek 10606 bytes, 193 rader, SHA-256 f93714147c547dfa

    file: tests/models/qwen_image/test_image_vae.cpp
    category: ours-only
    hunks: 1
    anchors: decoder_mid_block_attentions_0_to_qkv_weight, upsample2x, NpyArray, read_npy
    does: kallfil for test_image_vae.cpp; familj image_tests
      R: present, T: absent, F: absent; ankaret matt i git show R:tests/models/qwen_image/test_image_vae.cpp (decoder_mid_block_attentions_0_to_qkv_weight=1 forekomster; upsample2x=2 forekomster; NpyArray=6 forekomster; read_npy=4 forekomster)
      ankartier A (T-forekomster 0,0,0,0, R-spridning 1,5,19,31)
      referenser fran inkluderade targets: tests/models/qwen_image/tests.cmake
      ovriga referenser fran R: docs/maintainer/image-lane.copy-set.json, tests/models/qwen_image/test_image_vae_prod_cuda.cu
      genererad CMake-metadata: tests/infernix_image_vae_test.vcxproj
      storlek 19958 bytes, 440 rader, SHA-256 d38da0bf02b009f1

    file: tests/models/qwen_image/test_image_vae_encode_prod_cuda.cu
    category: ours-only
    hunks: 1
    anchors: IMAGE_VAE_ENCODE_PROD_TEST, from_bf16, run_leg
    does: CUDA-kalla for test_image_vae_encode_prod_cuda.cu; familj image_tests
      R: present, T: absent, F: absent; ankaret matt i git show R:tests/models/qwen_image/test_image_vae_encode_prod_cuda.cu (IMAGE_VAE_ENCODE_PROD_TEST=4 forekomster; from_bf16=2 forekomster; run_leg=2 forekomster)
      ankartier A/B (T-forekomster 0,3,1, R-spridning 1,25,2)
      referenser fran inkluderade targets: tests/models/qwen_image/tests.cmake
      ovriga referenser fran R: docs/maintainer/image-lane.copy-set.json
      genererad CMake-metadata: tests/infernix_image_vae_encode_prod_cuda_test.vcxproj
      storlek 6269 bytes, 137 rader, SHA-256 093bfb4fbe882eee

    file: tests/models/qwen_image/test_image_vae_prod_cuda.cu
    category: ours-only
    hunks: 1
    anchors: decoder_mid_block_attentions_0_, transpose_u16_kernel, HostStages, upsample2x
    does: CUDA-kalla for test_image_vae_prod_cuda.cu; familj image_tests
      R: present, T: absent, F: absent; ankaret matt i git show R:tests/models/qwen_image/test_image_vae_prod_cuda.cu (decoder_mid_block_attentions_0_=1 forekomster; transpose_u16_kernel=2 forekomster; HostStages=2 forekomster; upsample2x=2 forekomster)
      ankartier A (T-forekomster 0,0,0,0, R-spridning 4,4,4,5)
      referenser fran inkluderade targets: tests/models/qwen_image/tests.cmake
      ovriga referenser fran R: docs/maintainer/image-lane.copy-set.json, tests/models/qwen_image/test_image_pipeline_prod_cuda.cu
      genererad CMake-metadata: tests/infernix_image_vae_prod_cuda_test.vcxproj
      storlek 33121 bytes, 722 rader, SHA-256 af23fa698b98f6da

    file: tests/models/qwen_image/test_image_vae_topology.cpp
    category: ours-only
    hunks: 1
    anchors: test_image_artifact_constants, bind_the_stored_rows, shipped_decoder_rows, gate_real_artifact
    does: kallfil for test_image_vae_topology.cpp; familj image_tests
      R: present, T: absent, F: absent; ankaret matt i git show R:tests/models/qwen_image/test_image_vae_topology.cpp (test_image_artifact_constants=1 forekomster; bind_the_stored_rows=11 forekomster; shipped_decoder_rows=11 forekomster; gate_real_artifact=2 forekomster)
      ankartier A (T-forekomster 0,0,0,0, R-spridning 6,1,1,2)
      referenser fran inkluderade targets: tests/models/qwen_image/tests.cmake
      ovriga referenser fran R: docs/maintainer/image-lane.copy-set.json, src/models/qwen_image/image_weights.cpp, tests/models/qwen_image/test_image_resident_ledger.cpp, tests/models/qwen_image/vae_topology_fixture.h, tests/test_image_device_need.cpp
      genererad CMake-metadata: tests/infernix_image_vae_topology_test.vcxproj
      storlek 49246 bytes, 813 rader, SHA-256 c8fc2e64c46543f0

    file: tests/models/qwen_image/test_image_vision_prod_cuda.cu
    category: ours-only
    hunks: 1
    anchors: qwen_image, g_image_device_alloc_fail_after, gate_boundary, diff_norm
    does: CUDA-kalla for test_image_vision_prod_cuda.cu; familj image_tests
      R: present, T: absent, F: absent; ankaret matt i git show R:tests/models/qwen_image/test_image_vision_prod_cuda.cu (qwen_image=7 forekomster; g_image_device_alloc_fail_after=3 forekomster; gate_boundary=2 forekomster; diff_norm=7 forekomster)
      ankartier A (T-forekomster 0,0,0,0, R-spridning 137,3,1,1)
      referenser fran inkluderade targets: tests/models/qwen_image/tests.cmake
      ovriga referenser fran R: docs/maintainer/image-lane.copy-set.json
      genererad CMake-metadata: tests/infernix_image_vision_prod_cuda_test.vcxproj
      storlek 21485 bytes, 380 rader, SHA-256 d628b99b48401f3c

    file: tests/models/qwen_image/test_joint_layout.cpp
    category: ours-only
    hunks: 1
    anchors: infernix_image_artifact_constants_test, gate_against_reference, gate_adjacent_images, gate_token_count
    does: kallfil for test_joint_layout.cpp; familj image_tests
      R: present, T: absent, F: absent; ankaret matt i git show R:tests/models/qwen_image/test_joint_layout.cpp (infernix_image_artifact_constants_test=2 forekomster; gate_against_reference=2 forekomster; gate_adjacent_images=2 forekomster; gate_token_count=2 forekomster)
      ankartier A (T-forekomster 0,0,0,0, R-spridning 5,1,1,2)
      referenser fran inkluderade targets: tests/models/qwen_image/tests.cmake
      ovriga referenser fran R: docs/maintainer/image-lane.copy-set.json, docs/superpowers/specs/2026-10-31-image-edit-prompt-admission-design.md
      genererad CMake-metadata: tests/infernix_image_joint_layout_test.vcxproj
      storlek 25505 bytes, 453 rader, SHA-256 6c5c61b02fa0bd00

    file: tests/models/qwen_image/test_skinny_linear.cu
    category: ours-only
    hunks: 1
    anchors: cudaGetDeviceProperties, run_config, from_bf16, BfWeight
    does: CUDA-kalla for test_skinny_linear.cu; familj image_tests
      R: present, T: absent, F: absent; ankaret matt i git show R:tests/models/qwen_image/test_skinny_linear.cu (cudaGetDeviceProperties=1 forekomster; run_config=8 forekomster; from_bf16=5 forekomster; BfWeight=3 forekomster)
      ankartier A/B (T-forekomster 23,1,3,0, R-spridning 24,2,25,5)
      referenser fran inkluderade targets: tests/models/qwen_image/tests.cmake
      ovriga referenser fran R: docs/maintainer/image-lane.copy-set.json
      genererad CMake-metadata: tests/infernix_image_skinny_linear_test.vcxproj
      storlek 9218 bytes, 231 rader, SHA-256 29ae3bf8d977219b

    file: tests/models/qwen_image/test_vae_encode_ops.cu
    category: ours-only
    hunks: 1
    anchors: uniform_real_distribution, oracle_conv2d_s2, oracle_avg_down, expect_reject
    does: CUDA-kalla for test_vae_encode_ops.cu; familj image_tests
      R: present, T: absent, F: absent; ankaret matt i git show R:tests/models/qwen_image/test_vae_encode_ops.cu (uniform_real_distribution=1 forekomster; oracle_conv2d_s2=3 forekomster; oracle_avg_down=2 forekomster; expect_reject=6 forekomster)
      ankartier A/B (T-forekomster 43,0,0,3, R-spridning 26,1,1,4)
      referenser fran inkluderade targets: tests/models/qwen_image/tests.cmake
      ovriga referenser fran R: docs/maintainer/image-lane.copy-set.json
      genererad CMake-metadata: tests/infernix_image_vae_encode_ops_test.vcxproj
      storlek 13469 bytes, 322 rader, SHA-256 b01b006cb70539b6

    file: tests/models/qwen_image/test_vae_spatial_attn.cu
    category: ours-only
    hunks: 1
    anchors: uniform_real_distribution, expect_reject, random_plane, check_bound
    does: CUDA-kalla for test_vae_spatial_attn.cu; familj image_tests
      R: present, T: absent, F: absent; ankaret matt i git show R:tests/models/qwen_image/test_vae_spatial_attn.cu (uniform_real_distribution=1 forekomster; expect_reject=3 forekomster; random_plane=3 forekomster; check_bound=3 forekomster)
      ankartier B (T-forekomster 43,3,1,2, R-spridning 26,4,3,2)
      referenser fran inkluderade targets: tests/models/qwen_image/tests.cmake
      ovriga referenser fran R: docs/maintainer/image-lane.copy-set.json
      genererad CMake-metadata: tests/infernix_image_vae_spatial_attn_test.vcxproj
      storlek 11789 bytes, 277 rader, SHA-256 8037534573de6de8

    file: tests/models/qwen_image/tests.cmake
    category: ours-only
    hunks: 1
    anchors: infernix_image_edit_pipeline_prod_cuda_test, infernix_image_vae_encode_prod_cuda_test, infernix_image_block_fp8_prod_cuda_test, infernix_image_depth_fp8_prod_cuda_test
    does: byggregistrering for tests.cmake; familj image_tests
      R: present, T: absent, F: absent; ankaret matt i git show R:tests/models/qwen_image/tests.cmake (infernix_image_edit_pipeline_prod_cuda_test=2 forekomster; infernix_image_vae_encode_prod_cuda_test=2 forekomster; infernix_image_block_fp8_prod_cuda_test=2 forekomster; infernix_image_depth_fp8_prod_cuda_test=2 forekomster)
      ankartier A (T-forekomster 0,0,0,0, R-spridning 4,6,1,1)
      referenser fran inkluderade targets: src/serve/image_lane.sources.cmake, tests/CMakeLists.txt, tests/cmake/ProductTests.cmake, tests/models/qwen4_exp/image_lane_tests.cmake, tests/models/qwen4_exp/tests.cmake, tests/ops/image_lane.tests.cmake
      ovriga referenser fran R: docs/maintainer/image-integration-points.md, docs/maintainer/image-lane.copy-set.json, docs/maintainer/qwen3_8-flash-next-design.md, docs/research/2026-11-24-image-edit-port-assessment.md, docs/research/2026-11-24-image-port-cheap-wins.md
      genererad CMake-metadata: ZERO_CHECK.vcxproj, tests/_task2_c1_red.vcxproj, tests/_task2_capabilities_probe.vcxproj, tests/_task4_capabilities_probe.vcxproj
      storlek 40965 bytes, 532 rader, SHA-256 f1072601faabb848

    file: tests/models/qwen_image/vae_topology_fixture.h
    category: ours-only
    hunks: 1
    anchors: qwen_image, expected_dit_max_top_level_object_bytes, INFERNIX_SOURCE_DIR
    does: header for vae_topology_fixture.h; familj image_tests
      R: present, T: absent, F: absent; ankaret matt i git show R:tests/models/qwen_image/vae_topology_fixture.h (qwen_image=30 forekomster; expected_dit_max_top_level_object_bytes=1 forekomster; INFERNIX_SOURCE_DIR=4 forekomster)
      ankartier A/B (T-forekomster 0,0,29, R-spridning 137,4,16)
      referenser fran inkluderade targets: tests/cmake/image_lane_tests.cmake, tests/models/qwen_image/tests.cmake
      ovriga referenser fran R: docs/maintainer/image-lane.copy-set.json, src/models/qwen_image/image_device_need.h, src/models/qwen_image/image_weights.cpp, src/models/qwen_image/image_weights.h, tests/models/qwen_image/test_image_resident_ledger.cpp
      storlek 15840 bytes, 235 rader, SHA-256 5e3c104e33786591

    file: tests/models/qwen4_exp/test_image_interlude_pause_resume_real.cu
    category: ours-only
    hunks: 1
    anchors: infernix_qwen4_exp_image_interlude_pause_resume_real_test, no_progress_warnings, saw_prefill, kBaselineTokens
    does: CUDA-kalla for test_image_interlude_pause_resume_real.cu; familj image_tests
      R: present, T: absent, F: absent; ankaret matt i git show R:tests/models/qwen4_exp/test_image_interlude_pause_resume_real.cu (infernix_qwen4_exp_image_interlude_pause_resume_real_test=2 forekomster; no_progress_warnings=5 forekomster; saw_prefill=4 forekomster; kBaselineTokens=4 forekomster)
      ankartier A (T-forekomster 0,0,0,0, R-spridning 2,1,1,1)
      referenser fran inkluderade targets: tests/models/qwen4_exp/image_lane_tests.cmake
      ovriga referenser fran R: docs/maintainer/image-lane.copy-set.json
      genererad CMake-metadata: tests/infernix_qwen4_exp_image_interlude_pause_resume_real_test.vcxproj
      storlek 20103 bytes, 338 rader, SHA-256 2a908474d811db44
      ingen T-motsvarighet (varken tests/models/qwen4_exp/test_image_interlude_pause_resume_real.cu eller tests/models/qwen4/test_image_interlude_pause_resume_real.cu finns i taggen), filen ar skapad av grenen: raden far sta som ours-only utan bucket (matt med `git ls-tree -r --name-only windows-2026.12.11 -- <path>`)
      matt med `py -3.13 -I -X utf8 tools/measure_lane_hunks.py fbebb0c02 tests/models/qwen4_exp/test_image_interlude_pause_resume_real.cu`: upstream=yes, lines=16, lane_lines=0, hunks=0; som tillagd fil ar hela fila ett addition mot T, vilket ar radens hunks: 1

## Familj: portverktyg (10 filer)

    file: docs/maintainer/image-lane.copy-set.json
    category: ours-only
    hunks: 1
    anchors: generated_by, exclusions
    does: JSON-data for image-lane.copy-set.json; familj portverktyg
      R: present, T: absent, F: absent; ankaret matt i git show R:docs/maintainer/image-lane.copy-set.json (generated_by=1 forekomster; exclusions=1 forekomster)
      ankartier A/B (T-forekomster 0,48, R-spridning 5,21)
      referenser fran inkluderade targets: inga i CMake (96 CMake-filer i R sokta pa filnamn och sokvag)
      ovriga referenser fran R: docs/maintainer/image-integration-points.md, tools/check_image_seams.py, tools/image_lane_copy_set.py, tools/port_lane.ps1
      storlek 10117 bytes, 207 rader, SHA-256 6bce847f294e099b
**Ommtatt pa basen `windows-2026.12.29` vid `1eb56bd1b`:** filen var deriverad fore anmalan av
testsviterna (`tests/CMakeLists.txt:15-17` och `tests/ops/tests.cmake:360-363`), sa den saknade
de 55 kallfilerna som de nyregistrerade suaterna behovde; `tools/image_lane_copy_set.py --write-json`
ger nu 195 filer och `--check` svarar `VERDICT: copy set is current (195 files)`.

    file: tools/check_image_seams.py
    category: ours-only
    hunks: 1
    anchors: check_image_seams, EXIT_MANIFEST_UNUSABLE, EXIT_MISSING_ANCHOR, resolve_repo_root
    does: Python-verktyg for check_image_seams.py; familj portverktyg
      R: present, T: absent, F: absent; ankaret matt i git show R:tools/check_image_seams.py (check_image_seams=3 forekomster; EXIT_MANIFEST_UNUSABLE=2 forekomster; EXIT_MISSING_ANCHOR=3 forekomster; resolve_repo_root=2 forekomster)
      ankartier A (T-forekomster 0,0,0,0, R-spridning 8,1,1,1)
      referenser fran inkluderade targets: inga i CMake (96 CMake-filer i R sokta pa filnamn och sokvag)
      ovriga referenser fran R: docs/maintainer/image-integration-points.md, docs/maintainer/image-lane.copy-set.json, tools/image_lane_copy_set.py, tools/image_lane_patch_series.py, tools/image_upstream_dryrun.ps1
      storlek 25496 bytes, 550 rader, SHA-256 10e4af3526016a1e

    file: tools/image_lane_copy_set.py
    category: ours-only
    hunks: 1
    anchors: image_lane_copy_set, infernix_machine_calibration_test, LANE_TEST_ADDITIONS, TEST_MANIFEST_RE
    does: Python-verktyg for image_lane_copy_set.py; familj portverktyg
      R: present, T: absent, F: absent; ankaret matt i git show R:tools/image_lane_copy_set.py (image_lane_copy_set=4 forekomster; infernix_machine_calibration_test=1 forekomster; LANE_TEST_ADDITIONS=3 forekomster; TEST_MANIFEST_RE=3 forekomster)
      ankartier A (T-forekomster 0,0,0,0, R-spridning 5,3,2,1)
      referenser fran inkluderade targets: inga i CMake (96 CMake-filer i R sokta pa filnamn och sokvag)
      ovriga referenser fran R: docs/maintainer/image-integration-points.md, docs/maintainer/image-lane.copy-set.json, tools/check_image_seams.py, tools/port_lane.ps1
      storlek 19475 bytes, 355 rader, SHA-256 5e7e4fbba94203bc

    file: tools/image_upstream_dryrun.ps1
    category: ours-only
    hunks: 1
    anchors: e86ffff16ec391929d0f83a914ee739561d2da17, wtRegistered, ffmpegHeads, tripletTree
    does: PowerShell-skript for image_upstream_dryrun.ps1; familj portverktyg
      R: present, T: absent, F: absent; ankaret matt i git show R:tools/image_upstream_dryrun.ps1 (e86ffff16ec391929d0f83a914ee739561d2da17=1 forekomster; wtRegistered=5 forekomster; ffmpegHeads=3 forekomster; tripletTree=8 forekomster)
      ankartier A (T-forekomster 0,0,0,0, R-spridning 2,1,1,1)
      referenser fran inkluderade targets: inga i CMake (96 CMake-filer i R sokta pa filnamn och sokvag)
      ovriga referenser fran R: docs/maintainer/image-integration-points.md
      storlek 33085 bytes, 628 rader, SHA-256 17855c5fb5982128

    file: tools/measure_lane_hunks.py
    category: ours-only
    hunks: 1
    anchors: measure_lane_hunks, kChatImageToolName, VOCAB_OLD, git_show
    does: Python-verktyg for measure_lane_hunks.py; familj portverktyg
      R: present, T: absent, F: absent; ankaret matt i git show R:tools/measure_lane_hunks.py (measure_lane_hunks=1 forekomster; kChatImageToolName=1 forekomster; VOCAB_OLD=2 forekomster; git_show=2 forekomster)
      ankartier A (T-forekomster 0,0,0,0, R-spridning 4,10,1,1)
      referenser fran inkluderade targets: inga i CMake (96 CMake-filer i R sokta pa filnamn och sokvag)
      ovriga referenser fran R: docs/maintainer/image-integration-points.md, docs/maintainer/image-lane.copy-set.json, tools/image_lane_copy_set.py
      storlek 3333 bytes, 77 rader, SHA-256 6b151474fb5593b3

    file: tools/port_lane.ps1
    category: ours-only
    hunks: 1
    anchors: infernix_image_generation_service_test, missingSource, resolveTarget, skippedManual
    does: PowerShell-skript for port_lane.ps1; familj portverktyg
      R: present, T: absent, F: absent; ankaret matt i git show R:tools/port_lane.ps1 (infernix_image_generation_service_test=1 forekomster; missingSource=4 forekomster; resolveTarget=3 forekomster; skippedManual=4 forekomster)
      ankartier A (T-forekomster 0,0,0,0, R-spridning 21,1,1,1)
      referenser fran inkluderade targets: inga i CMake (96 CMake-filer i R sokta pa filnamn och sokvag)
      ovriga referenser fran R: docs/maintainer/image-integration-points.md, docs/maintainer/image-lane.copy-set.json, tools/check_image_seams.py, tools/image_lane_copy_set.py
      storlek 15547 bytes, 283 rader, SHA-256 311993c1660db874

    file: configure_port.bat
    category: ours-only
    hunks: 1
    anchors: VCPKG_TARGET_TRIPLET, CMAKE_CUDA_ARCHITECTURES, INFERNIX_BUILD_APPS, vcvars64
    does: Batch-skript for configure_port.bat; familj portverktyg
      R: present, T: absent, F: absent; ankaret matt i git show R:configure_port.bat (VCPKG_TARGET_TRIPLET=2 forekomster; CMAKE_CUDA_ARCHITECTURES=1 forekomster; INFERNIX_BUILD_APPS=1 forekomster; vcvars64=2 forekomster)
      ankartier B (T-forekomster 6,5,6,5, R-spridning 10,7,12,7)
      referenser fran inkluderade targets: inga i CMake (96 CMake-filer i R sokta pa filnamn och sokvag)
      ovriga referenser fran R: docs/maintainer/upstream-port.md
      storlek 1319 bytes, 30 rader, SHA-256 404fcccc777ba4bd
      matt med `py -3.13 -I -X utf8 tools/measure_lane_hunks.py fbebb0c02 configure_port.bat`: upstream=yes, lane_lines=0, hunks=0 (fila bar inga lane-token); som tillagd fil ar hela fila ett addition mot T, vilket ar radens hunks: 1

    file: tests/port/test_check_manifest_set.py
    category: ours-only
    hunks: 1
    anchors: check_manifest_paths, EXIT_MANIFEST_UNUSABLE, SEAM_ROW, FORK_ROW_BROKEN
    does: Python-verktyg for test_check_manifest_set.py; familj portverktyg
      R: present, T: absent, F: absent; ankaret matt i git show R:tests/port/test_check_manifest_set.py (check_manifest_paths=9 forekomster; EXIT_MANIFEST_UNUSABLE=5 forekomster; SEAM_ROW=2 forekomster; FORK_ROW_BROKEN=2 forekomster)
      ankartier A (T-forekomster 0,0,0,0, R-spridning 4,5,1,1)
      referenser fran inkluderade targets: tests/cmake/CoreTests.cmake
      ovriga referenser fran R: docs/maintainer/image-lane.copy-set.json, docs/maintainer/upstream-port.md, tests/port/test_ours_only_gate.py
      genererad CMake-metadata: ingen egen vcxproj (add_test kor Python direkt som infernix_port_manifest_set_tool_test)
      storlek 6110 bytes, 124 rader, SHA-256 782fe7752cf5760a
      matt med `py -3.13 -I -X utf8 tools/measure_lane_hunks.py fbebb0c02 tests/port/test_check_manifest_set.py`: upstream=yes, lines=4, lane_lines=0, hunks=0; som tillagd fil ar hela fila ett addition mot T, vilket ar radens hunks: 1

    file: tests/port/test_copy_set_completeness.py
    category: ours-only
    hunks: 1
    anchors: COPYSET_INCOMPLETE, ANKARTOM_JA, FORK_COPIES, LANE_SEED
    does: Python-verktyg for test_copy_set_completeness.py; familj portverktyg
      R: present, T: absent, F: absent; ankaret matt i git show R:tests/port/test_copy_set_completeness.py (COPYSET_INCOMPLETE=8 forekomster; ANKARTOM_JA=4 forekomster; FORK_COPIES=9 forekomster; LANE_SEED=4 forekomster)
      ankartier A (T-forekomster 0,0,0,0, R-spridning 5,1,1,1)
      referenser fran inkluderade targets: tests/cmake/CoreTests.cmake
      ovriga referenser fran R: docs/maintainer/fork-legs-in-upstream-files.md, docs/maintainer/image-lane.copy-set.json, docs/maintainer/upstream-port.md
      genererad CMake-metadata: ingen egen vcxproj (add_test kor Python direkt som infernix_port_copy_set_completeness_test)
      storlek 15396 bytes, 294 rader, SHA-256 5e32fd6543d3e89f
      matt med `py -3.13 -I -X utf8 tools/measure_lane_hunks.py fbebb0c02 tests/port/test_copy_set_completeness.py`: upstream=yes, lines=10, lane_lines=0, hunks=0; som tillagd fil ar hela fila ett addition mot T, vilket ar radens hunks: 1

    file: tests/port/test_ours_only_gate.py
    category: ours-only
    hunks: 1
    anchors: RENAMED_R_FILE, ALL_FORK_FILES, prov_row, exempt_entry
    does: Python-verktyg for test_ours_only_gate.py; familj portverktyg
      R: present, T: absent, F: absent; ankaret matt i git show R:tests/port/test_ours_only_gate.py (RENAMED_R_FILE=14 forekomster; ALL_FORK_FILES=9 forekomster; prov_row=13 forekomster; exempt_entry=12 forekomster)
      ankartier A (T-forekomster 0,0,0,0, R-spridning 1,1,1,1)
      referenser fran inkluderade targets: tests/cmake/CoreTests.cmake
      ovriga referenser fran R: docs/maintainer/image-lane.copy-set.json, docs/maintainer/upstream-port.md
      genererad CMake-metadata: ingen egen vcxproj (add_test kor Python direkt som infernix_port_ours_only_gate_test)
      storlek 60542 bytes, 1083 rader, SHA-256 a075d6cf428faca3
      matt med `py -3.13 -I -X utf8 tools/measure_lane_hunks.py fbebb0c02 tests/port/test_ours_only_gate.py`: upstream=yes, lines=23, lane_lines=0, hunks=0; som tillagd fil ar hela fila ett addition mot T, vilket ar radens hunks: 1

## Familj: image-spike (4 filer)

    file: image-spike/_compare.py
    category: ours-only
    hunks: 1
    anchors: _compare, interpolation
    does: Python-verktyg for _compare.py; familj image-spike
      R: present, T: absent, F: absent; ankaret matt i git show R:image-spike/_compare.py (_compare=1 forekomster; interpolation=2 forekomster)
      ankartier B (T-forekomster 26,8, R-spridning 16,13)
      referenser fran inkluderade targets: inga i CMake (96 CMake-filer i R sokta pa filnamn och sokvag)
      ovriga referenser fran R: docs/maintainer/qwen3_8-flash-next-design.md, docs/superpowers/plans/2026-10-31-image-edit-lanczos-resize.md
      storlek 936 bytes, 30 rader, SHA-256 48ef739dd3c4f4cd

    file: image-spike/_tone.py
    category: ours-only
    hunks: 1
    anchors: _tone, SystemExit
    does: Python-verktyg for _tone.py; familj image-spike
      R: present, T: absent, F: absent; ankaret matt i git show R:image-spike/_tone.py (_tone=1 forekomster; SystemExit=1 forekomster)
      ankartier A/B (T-forekomster 0,83, R-spridning 4,55)
      referenser fran inkluderade targets: inga i CMake (96 CMake-filer i R sokta pa filnamn och sokvag)
      ovriga referenser fran R: docs/superpowers/specs/2026-10-31-image-edit-lora-design.md
      storlek 1196 bytes, 34 rader, SHA-256 bdd40f26583ffc93

    file: image-spike/blackout_bundle_a.ps1
    category: ours-only
    hunks: 1
    anchors: infernix_qwen4_exp_image_interlude_failures_real_test, imageOraclePipe, imageArtifact, imageOracle
    does: PowerShell-skript for blackout_bundle_a.ps1; familj image-spike
      R: present, T: absent, F: absent; ankaret matt i git show R:image-spike/blackout_bundle_a.ps1 (infernix_qwen4_exp_image_interlude_failures_real_test=1 forekomster; imageOraclePipe=2 forekomster; imageArtifact=3 forekomster; imageOracle=5 forekomster)
      ankartier A (T-forekomster 0,0,0,0, R-spridning 6,5,9,5)
      referenser fran inkluderade targets: inga i CMake (96 CMake-filer i R sokta pa filnamn och sokvag)
      ovriga referenser fran R: docs/superpowers/plans/2026-10-22-image-chat-args-retention.md, docs/superpowers/plans/2026-10-22-image-timing.md, docs/superpowers/specs/2026-10-22-image-timing-design.md
      storlek 8967 bytes, 161 rader, SHA-256 2567f1e53e75075f

    file: image-spike/memcpy_probe.py
    category: ours-only
    hunks: 1
    anchors: perf_counter, REPEATS, BLOCK
    does: Python-verktyg for memcpy_probe.py; familj image-spike
      R: present, T: absent, F: absent; ankaret matt i git show R:image-spike/memcpy_probe.py (perf_counter=4 forekomster; REPEATS=5 forekomster; BLOCK=8 forekomster)
      ankartier A/B (T-forekomster 12,0,29, R-spridning 11,1,32)
      referenser fran inkluderade targets: inga i CMake (96 CMake-filer i R sokta pa filnamn och sokvag)
      ovriga referenser fran R: docs/superpowers/specs/2026-10-22-image-timing-design.md
      storlek 1772 bytes, 56 rader, SHA-256 98b2c92a493e04b0

## Familj: vae_decoder_guards (1 filer)

    file: tests/ops/test_vae_decoder_guards.cpp
    category: ours-only
    hunks: 1
    anchors: VAE_DECODER_GUARDS_TEST, avg_down, zero_channel, indivisible
    does: kallfil for test_vae_decoder_guards.cpp; familj vae_decoder_guards
      R: present, T: absent, F: absent; ankaret matt i git show R:tests/ops/test_vae_decoder_guards.cpp (VAE_DECODER_GUARDS_TEST=2 forekomster; avg_down=15 forekomster; zero_channel=3 forekomster; indivisible=2 forekomster)
      ankartier A/A/A/B (T-forekomster 0,0,0,11, R-spridning 1,11,1,14)
      referenser fran inkluderade targets: tests/ops/image_lane.tests.cmake
      ovriga referenser fran R: docs/maintainer/image-lane.copy-set.json
      genererad CMake-metadata: tests/infernix_vae_decoder_guards_test.vcxproj
      storlek 7220 bytes, 149 rader, SHA-256 6a49a186c9d1602b
      ingen T-motsvarighet (tests/ops/test_vae_decoder_guards.cpp finns inte i taggen), filen ar skapad av grenen: raden far sta som ours-only utan bucket (matt med `git ls-tree -r --name-only windows-2026.12.11 -- tests/ops/test_vae_decoder_guards.cpp`)
      testar avvisningarna i vae_decoder-wrappererna (avg_down/dupup3d-divisorn) fore lansering, host-only utan CUDA-enhet (tests/ops/image_lane.tests.cmake:31-38, matt i git show R:tests/ops/image_lane.tests.cmake)
      matt med `py -3.13 -I -X utf8 tools/measure_lane_hunks.py fbebb0c02 tests/ops/test_vae_decoder_guards.cpp`: upstream=yes, lines=1, lane_lines=0, hunks=0; som tillagd fil ar hela fila ett addition mot T, vilket ar radens hunks: 1

## Familj: prompt_enhancer (3 filer)

    file: tests/prompt_enhancer/test_pe_worker_leak_chain.py
    category: ours-only
    hunks: 1
    anchors: describe_owner_chain, OwnerChainTest, TensorLike, weight_iter
    does: Python-verktyg for test_pe_worker_leak_chain.py; familj prompt_enhancer
      R: present, T: absent, F: absent; ankaret matt i git show R:tests/prompt_enhancer/test_pe_worker_leak_chain.py (describe_owner_chain=7 forekomster; OwnerChainTest=1 forekomster; TensorLike=6 forekomster; weight_iter=4 forekomster)
      ankartier A/A/A/B (T-forekomster 0,0,0,1, R-spridning 2,1,2,2)
      referenser fran inkluderade targets: inga i CMake (96 CMake-filer i R sokta pa filnamn och sokvag)
      ovriga referenser fran R: docs/maintainer/image-lane.copy-set.json, tests/prompt_enhancer/test_pe_worker_release_parameters.py
      storlek 8598 bytes, 154 rader, SHA-256 22ee20da4d1424b9
      inte samlat in av pytest.ini: testpaths (matt i git show R:pytest.ini, som namner test_pe_worker_int8.py, _prequantized_load.py och _stop_tokens.py men inte dessa tre) - kors som en egen unittest
      matt med `py -3.13 -I -X utf8 tools/measure_lane_hunks.py fbebb0c02 tests/prompt_enhancer/test_pe_worker_leak_chain.py`: upstream=yes, lines=2, lane_lines=0, hunks=0; som tillagd fil ar hela fila ett addition mot T, vilket ar radens hunks: 1

    file: tests/prompt_enhancer/test_pe_worker_release_parameters.py
    category: ours-only
    hunks: 1
    anchors: ReleaseParametersTest, ModuleLike, build_graph, release_parameters
    does: Python-verktyg for test_pe_worker_release_parameters.py; familj prompt_enhancer
      R: present, T: absent, F: absent; ankaret matt i git show R:tests/prompt_enhancer/test_pe_worker_release_parameters.py (ReleaseParametersTest=1 forekomster; ModuleLike=3 forekomster; build_graph=4 forekomster; release_parameters=6 forekomster)
      ankartier A (T-forekomster 0,0,0,0, R-spridning 1,3,1,3)
      referenser fran inkluderade targets: inga i CMake (96 CMake-filer i R sokta pa filnamn och sokvag)
      ovriga referenser fran R: docs/maintainer/image-lane.copy-set.json
      storlek 4972 bytes, 112 rader, SHA-256 ce66d5483080aa1a
      inte samlat in av pytest.ini: testpaths (matt i git show R:pytest.ini) - kors som en egen unittest
      matt med `py -3.13 -I -X utf8 tools/measure_lane_hunks.py fbebb0c02 tests/prompt_enhancer/test_pe_worker_release_parameters.py`: upstream=yes, lines=3, lane_lines=0, hunks=0; som tillagd fil ar hela fila ett addition mot T, vilket ar radens hunks: 1

    file: tests/prompt_enhancer/test_pe_worker_token_budget.py
    category: ours-only
    hunks: 1
    anchors: SHIPPED_BUDGET, EditSamplingTest, RewriteReportsWhatItRanTest, _Processor
    does: Python-verktyg for test_pe_worker_token_budget.py; familj prompt_enhancer
      R: present, T: absent, F: absent; ankaret matt i git show R:tests/prompt_enhancer/test_pe_worker_token_budget.py (SHIPPED_BUDGET=5 forekomster; EditSamplingTest=1 forekomster; RewriteReportsWhatItRanTest=1 forekomster; _Processor=2 forekomster)
      ankartier A/A/A/B (T-forekomster 0,0,0,1, R-spridning 1,1,1,3)
      referenser fran inkluderade targets: inga i CMake (96 CMake-filer i R sokta pa filnamn och sokvag)
      ovriga referenser fran R: docs/maintainer/image-lane.copy-set.json
      storlek 5926 bytes, 164 rader, SHA-256 ee16b6b5afbcc891
      inte samlat in av pytest.ini: testpaths (matt i git show R:pytest.ini) - kors som en egen unittest
      matt med `py -3.13 -I -X utf8 tools/measure_lane_hunks.py fbebb0c02 tests/prompt_enhancer/test_pe_worker_token_budget.py`: upstream=yes, lines=7, lane_lines=0, hunks=0; som tillagd fil ar hela fila ett addition mot T, vilket ar radens hunks: 1

## Undantagna filer

En post per sokvag med en kod ur den slutna mangden. Ingen domantackning: varje
sokvag ar en positiv klassificering med bevis, aldrig ett satt att krympa listan.
Okand kod ar ett strukturellt fel (exit 2); `UNRESOLVED` failar grinden (exit 1).
Varje post bar dessutom `category: ours-only`: sektionen klassificerar en fil porten
LAGGER till, och en category-nyckel som inte provtas (radloopen hoppar over
undantagssektionerna) ar ett strukturellt fel det ocksa, med samma exit 2.

Kodforekomster: SPIKE_EXPERIMENTAL=175, DESIGN_DOC=35, COVERED_BY_MANIFEST_1=22, RESEARCH_NOTE=5.
Antal poster: 237. (Matt 2026-12-29 med grindens egen parser ar sektionen 252 poster: de
fyra koderna ovan ar 237, resten ar KEEP_OURS_IN_MANIFEST_2 18 och DUPLICATE_OF 1. De
fyra DESIGN_DOC-poster som lades till ar docs/maintainer/fork-only-files.md,
docs/maintainer/fork-legs-in-upstream-files.md, docs/maintainer/upstream-port.md och
docs/superpowers/plans/2026-12-28-image-host-pin-lease.md.)

De 5 RESEARCH_NOTE-posterna (docs/research/) ar LANDEDA hit 2026-12-16, byte-exakt fran R
med `git show R:docs/research/<fil>`, och SHA-256 for alla fem verifierad mot prefixen i poster nedan
(0 avvikelser). `F: absent` i dessa poster gallar commit F = a93eee5608a35e4e0b14cfccceee3146f402259e,
inte det aktuella tr: `git ls-tree -r a93eee5608a35e4e0b14cfccceee3146f402259e -- docs/research`
skriver ingenting och `git cat-file -e a93eee5608a35e4e0b14cfccceee3146f402259e:docs/research/<fil>`
failar for alla fem, sa pastaendet gallar efter landningen. Darfor losts alla 48
`ovriga referenser fran R:`-citat som namner docs/research/ (21 + 11 + 11 + 12 + 2) i traet.
docs/superpowers/** (28 filer under R) ar INTE landad och ar kvar en R-referens.

    file: include/infernix/image/yield_types.h
    category: ours-only
    reason: COVERED_BY_MANIFEST_1
    does: header; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 f1c0eb351c8ce0ff (git show R:include/infernix/image/yield_types.h)
      exakt matchande manifest 1-post: `### include/infernix/image/yield_types.h` i docs/maintainer/image-integration-points.md

    file: plugins/image/families/qwen_image_2_1_tower.cpp
    category: ours-only
    reason: COVERED_BY_MANIFEST_1
    does: kallfil; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 629af06b1497d4ec (git show R:plugins/image/families/qwen_image_2_1_tower.cpp)
      exakt matchande manifest 1-post: `### plugins/image/families/qwen_image_2_1_tower.cpp` i docs/maintainer/image-integration-points.md

    file: plugins/image/serve/chat_image_tool.cpp
    category: ours-only
    reason: COVERED_BY_MANIFEST_1
    does: kallfil; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 fca6daa047488b53 (git show R:plugins/image/serve/chat_image_tool.cpp)
      exakt matchande manifest 1-post: `### plugins/image/serve/chat_image_tool.cpp` i docs/maintainer/image-integration-points.md

    file: plugins/image/serve/image_module.cpp
    category: ours-only
    reason: COVERED_BY_MANIFEST_1
    does: kallfil; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 e8c1051e055c5853 (git show R:plugins/image/serve/image_module.cpp)
      exakt matchande manifest 1-post: `### plugins/image/serve/image_module.cpp` i docs/maintainer/image-integration-points.md

    file: src/models/qwen4/program/program.cpp
    category: ours-only
    reason: KEEP_OURS_IN_MANIFEST_2
    does: kallfil; klassificerad per fil, inte per doman
      R: present, T: present, F: present; SHA-256 e99efaedbd826e52 i R-blobben for den gamla sokvagen (git show R:src/models/qwen4_exp/program/program.cpp) och c69262c12920da05 hos oss (git show 3945b5437:src/models/qwen4/program/program.cpp), bada matta 2026-12-29
      exakt matchande manifest 1-post: `### src/models/qwen4/program/program.cpp` i docs/maintainer/image-integration-points.md
      Basen windows-2026.12.29 ager filen under sitt eget namn (namnbyte qwen4_exp->qwen4, matt: T: present for src/models/qwen4/program/program.cpp), och 12.29-omgangen bar over var leg under det namnet, sa posten heter nu src/models/qwen4/program/program.cpp och ar den keep-ours-post i manifest 2 `## Undantagna fran ankare` som ager den. Som qwen4_exp-sokvag finns den inte i 3945b5437 (matt med git cat-file -e: nej), och den ar darfor inte en tillagd fil pa denna basen och star i nagon familj

    file: src/models/qwen4/program/program_impl.h
    category: ours-only
    reason: KEEP_OURS_IN_MANIFEST_2
    does: header; klassificerad per fil, inte per doman
      R: present, T: present, F: present; SHA-256 49c3f6fa8edae0b6 i R-blobben for den gamla sokvagen (git show R:src/models/qwen4_exp/program/program_impl.h) och e0435fb74a0da4b2 hos oss (git show 3945b5437:src/models/qwen4/program/program_impl.h), bada matta 2026-12-29
      exakt matchande manifest 1-post: `### src/models/qwen4/program/program_impl.h` i docs/maintainer/image-integration-points.md
      Basen windows-2026.12.29 ager filen under sitt eget namn (namnbyte qwen4_exp->qwen4, matt: T: present for src/models/qwen4/program/program_impl.h), och 12.29-omgangen bar over var leg under det namnet, sa posten heter nu src/models/qwen4/program/program_impl.h och ar den keep-ours-post i manifest 2 `## Undantagna fran ankare` som ager den. Som qwen4_exp-sokvag finns den inte i 3945b5437 (matt med git cat-file -e: nej), och den ar darfor inte en tillagd fil pa denna basen och star i nagon familj. Manifest 1 har sin must-port-rad for just denna filen, med sina ankare omratta mot denna basen

    file: src/runtime/expert_offload/device_lease.cpp
    category: ours-only
    reason: COVERED_BY_MANIFEST_1
    does: kallfil; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 f5b2ecfe737395b7 (git show R:src/runtime/expert_offload/device_lease.cpp)
      exakt matchande manifest 1-post: `### src/runtime/expert_offload/device_lease.cpp` i docs/maintainer/image-integration-points.md

    file: src/serve/image_chat_hook.cpp
    category: ours-only
    reason: COVERED_BY_MANIFEST_1
    does: kallfil; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 6b98f98ae4a59e39 (git show R:src/serve/image_chat_hook.cpp)
      exakt matchande manifest 1-post: `### src/serve/image_chat_hook.cpp` i docs/maintainer/image-integration-points.md

    file: src/serve/image_chat_hook_null.cpp
    category: ours-only
    reason: COVERED_BY_MANIFEST_1
    does: kallfil; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 49a011488818dd47 (git show R:src/serve/image_chat_hook_null.cpp)
      exakt matchande manifest 1-post: `### src/serve/image_chat_hook_null.cpp` i docs/maintainer/image-integration-points.md

    file: src/serve/image_generation_service.cpp
    category: ours-only
    reason: COVERED_BY_MANIFEST_1
    does: kallfil; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 54740b866728de93 (git show R:src/serve/image_generation_service.cpp)
      exakt matchande manifest 1-post: `### src/serve/image_generation_service.cpp` i docs/maintainer/image-integration-points.md

    file: src/serve/image_job_store.cpp
    category: ours-only
    reason: COVERED_BY_MANIFEST_1
    does: kallfil; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 8b37db1caed21971 (git show R:src/serve/image_job_store.cpp)
      exakt matchande manifest 1-post: `### src/serve/image_job_store.cpp` i docs/maintainer/image-integration-points.md

    file: src/serve/image_lane.sources.cmake
    category: ours-only
    reason: COVERED_BY_MANIFEST_1
    does: byggregistrering; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 8a9a34c105e96078 (git show R:src/serve/image_lane.sources.cmake)
      exakt matchande manifest 1-post: `### src/serve/image_lane.sources.cmake` i docs/maintainer/image-integration-points.md

    file: src/serve/image_serve_options.cpp
    category: ours-only
    reason: COVERED_BY_MANIFEST_1
    does: kallfil; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 9499ebb3b0347c24 (git show R:src/serve/image_serve_options.cpp)
      exakt matchande manifest 1-post: `### src/serve/image_serve_options.cpp` i docs/maintainer/image-integration-points.md

    file: src/serve/image_startup.cpp
    category: ours-only
    reason: COVERED_BY_MANIFEST_1
    does: kallfil; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 569e8361706c2e45 (git show R:src/serve/image_startup.cpp)
      exakt matchande manifest 1-post: `### src/serve/image_startup.cpp` i docs/maintainer/image-integration-points.md

    file: src/serve/openai_images.cpp
    category: ours-only
    reason: COVERED_BY_MANIFEST_1
    does: kallfil; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 860ceeb84a90ceda (git show R:src/serve/openai_images.cpp)
      exakt matchande manifest 1-post: `### src/serve/openai_images.cpp` i docs/maintainer/image-integration-points.md

    file: src/serve/prompt_enhancer.cpp
    category: ours-only
    reason: COVERED_BY_MANIFEST_1
    does: kallfil; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 424c7075c59b75a7 (git show R:src/serve/prompt_enhancer.cpp)
      exakt matchande manifest 1-post: `### src/serve/prompt_enhancer.cpp` i docs/maintainer/image-integration-points.md

    file: src/serve/reference_image.cpp
    category: ours-only
    reason: COVERED_BY_MANIFEST_1
    does: kallfil; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 0921570782b6b729 (git show R:src/serve/reference_image.cpp)
      exakt matchande manifest 1-post: `### src/serve/reference_image.cpp` i docs/maintainer/image-integration-points.md

    file: tests/cmake/image_lane_tests.cmake
    category: ours-only
    reason: COVERED_BY_MANIFEST_1
    does: byggregistrering; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 426f3234a7c631f0 (git show R:tests/cmake/image_lane_tests.cmake)
      exakt matchande manifest 1-post: `### tests/cmake/image_lane_tests.cmake` i docs/maintainer/image-integration-points.md

    file: tests/models/qwen4_exp/image_lane_tests.cmake
    category: ours-only
    reason: COVERED_BY_MANIFEST_1
    does: byggregistrering; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 51ce265d316232f4 (git show R:tests/models/qwen4_exp/image_lane_tests.cmake)
      exakt matchande manifest 1-post: `### tests/models/qwen4_exp/image_lane_tests.cmake` i docs/maintainer/image-integration-points.md
      ingen T-motsvarighet (varken tests/models/qwen4_exp/image_lane_tests.cmake eller tests/models/qwen4/image_lane_tests.cmake finns i taggen), filen ar skapad av grenen (F: absent, matt): undantaget far sta som ours-only utan bucket

    file: tests/models/qwen4_exp/test_memory_plan.cpp
    category: ours-only
    reason: KEEP_OURS_IN_MANIFEST_2
    does: kallfil; klassificerad per fil, inte per doman
      R: present, T: absent, F: present; SHA-256 dc81668aaf178089 (git show R:tests/models/qwen4_exp/test_memory_plan.cpp)
      exakt matchande manifest 1-post: `### tests/models/qwen4_exp/test_memory_plan.cpp` i docs/maintainer/image-integration-points.md
      T-motsvarighet tests/models/qwen4/test_memory_plan.cpp (taggen har ingen tests/models/qwen4_exp/test_memory_plan.cpp-sokvag; namnbyte qwen4_exp->qwen4), keep-ours-post i manifest 2 `## Undantagna fran ankare`

    file: tests/models/qwen4_exp/tests.cmake
    category: ours-only
    reason: KEEP_OURS_IN_MANIFEST_2
    does: byggregistrering; klassificerad per fil, inte per doman
      R: present, T: absent, F: present; SHA-256 5ba93c63c00b83ad (git show R:tests/models/qwen4_exp/tests.cmake)
      exakt matchande manifest 1-post: `### tests/models/qwen4/tests.cmake` i docs/maintainer/image-integration-points.md (seam-raden flttad till taggens sokvag 2026-12-14, raden behaller `our path: tests/models/qwen4_exp/tests.cmake`)
      T-motsvarighet tests/models/qwen4/tests.cmake (taggen har ingen tests/models/qwen4_exp/tests.cmake-sokvag; namnbyte qwen4_exp->qwen4), keep-ours-post i manifest 2 `## Undantagna fran ankare`

    file: tests/ops/image_lane.tests.cmake
    category: ours-only
    reason: COVERED_BY_MANIFEST_1
    does: byggregistrering; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 b848ec5c2b564e9e (git show R:tests/ops/image_lane.tests.cmake)
      exakt matchande manifest 1-post: `### tests/ops/image_lane.tests.cmake` i docs/maintainer/image-integration-points.md

    file: Dflash2 experimental.md
    category: ours-only
    reason: DESIGN_DOC
    does: dokument; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 d29b7d9201ae89b9 (git show R:Dflash2 experimental.md)
      fortidaig implementeringsplan i rotfilen, ingen required consumer
      ingen fil i R namner Dflash2 experimental.md som en operativ ingang

    file: docs/maintainer/deepseek_v4_1-flash-design.md
    category: ours-only
    reason: DESIGN_DOC
    does: dokument; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 30df0587fad6d00f (git show R:docs/maintainer/deepseek_v4_1-flash-design.md)
      design for en modellfamilj som inte levereras i den har grenen, ingen required consumer

    file: docs/superpowers/plans/2026-10-21-image-heartbeat-progress.md
    category: ours-only
    reason: DESIGN_DOC
    does: dokument; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 c7217c9e07b24ff7 (git show R:docs/superpowers/plans/2026-10-21-image-heartbeat-progress.md)
      historisk plan/spec under docs/superpowers/, ingen required consumer i nagon inkluderad target
      0 traffar i genererad CMake-metadata

    file: docs/superpowers/plans/2026-10-21-image-memory-admission.md
    category: ours-only
    reason: DESIGN_DOC
    does: dokument; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 5d8ca6709ab0cdc6 (git show R:docs/superpowers/plans/2026-10-21-image-memory-admission.md)
      historisk plan/spec under docs/superpowers/, ingen required consumer i nagon inkluderad target
      0 traffar i genererad CMake-metadata

    file: docs/superpowers/plans/2026-10-22-image-chat-args-retention.md
    category: ours-only
    reason: DESIGN_DOC
    does: dokument; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 78a367af98fe3a5d (git show R:docs/superpowers/plans/2026-10-22-image-chat-args-retention.md)
      historisk plan/spec under docs/superpowers/, ingen required consumer i nagon inkluderad target
      0 traffar i genererad CMake-metadata

    file: docs/superpowers/plans/2026-10-22-image-timing.md
    category: ours-only
    reason: DESIGN_DOC
    does: dokument; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 c4003977ccd026f3 (git show R:docs/superpowers/plans/2026-10-22-image-timing.md)
      historisk plan/spec under docs/superpowers/, ingen required consumer i nagon inkluderad target
      0 traffar i genererad CMake-metadata

    file: docs/superpowers/plans/2026-10-31-image-edit-lanczos-resize.md
    category: ours-only
    reason: DESIGN_DOC
    does: dokument; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 daa88579700040f1 (git show R:docs/superpowers/plans/2026-10-31-image-edit-lanczos-resize.md)
      historisk plan/spec under docs/superpowers/, ingen required consumer i nagon inkluderad target
      0 traffar i genererad CMake-metadata

    file: docs/superpowers/plans/2026-11-14-image-family-plugin.md
    category: ours-only
    reason: DESIGN_DOC
    does: dokument; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 1ef4631d0e96079c (git show R:docs/superpowers/plans/2026-11-14-image-family-plugin.md)
      historisk plan/spec under docs/superpowers/, ingen required consumer i nagon inkluderad target
      0 traffar i genererad CMake-metadata

    file: docs/superpowers/plans/2026-11-29-image-need-ledger.md
    category: ours-only
    reason: DESIGN_DOC
    does: dokument; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 1611aa618117c85c (git show R:docs/superpowers/plans/2026-11-29-image-need-ledger.md)
      historisk plan/spec under docs/superpowers/, ingen required consumer i nagon inkluderad target
      0 traffar i genererad CMake-metadata

    file: docs/superpowers/specs/2026-10-21-image-heartbeat-progress-design.md
    category: ours-only
    reason: DESIGN_DOC
    does: dokument; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 2223ccc3ba3991f5 (git show R:docs/superpowers/specs/2026-10-21-image-heartbeat-progress-design.md)
      historisk plan/spec under docs/superpowers/, ingen required consumer i nagon inkluderad target
      0 traffar i genererad CMake-metadata

    file: docs/superpowers/specs/2026-10-21-image-memory-admission-design.md
    category: ours-only
    reason: DESIGN_DOC
    does: dokument; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 85a99b0bab80267d (git show R:docs/superpowers/specs/2026-10-21-image-memory-admission-design.md)
      historisk plan/spec under docs/superpowers/, ingen required consumer i nagon inkluderad target
      0 traffar i genererad CMake-metadata

    file: docs/superpowers/specs/2026-10-22-image-chat-args-retention-design.md
    category: ours-only
    reason: DESIGN_DOC
    does: dokument; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 2c463b7c42bc52de (git show R:docs/superpowers/specs/2026-10-22-image-chat-args-retention-design.md)
      historisk plan/spec under docs/superpowers/, ingen required consumer i nagon inkluderad target
      0 traffar i genererad CMake-metadata

    file: docs/superpowers/specs/2026-10-22-image-timing-design.md
    category: ours-only
    reason: DESIGN_DOC
    does: dokument; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 332e22fdd8d36876 (git show R:docs/superpowers/specs/2026-10-22-image-timing-design.md)
      historisk plan/spec under docs/superpowers/, ingen required consumer i nagon inkluderad target
      0 traffar i genererad CMake-metadata

    file: docs/superpowers/specs/2026-10-31-image-edit-canvas-aspect-design.md
    category: ours-only
    reason: DESIGN_DOC
    does: dokument; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 4a8441a01ed3eab5 (git show R:docs/superpowers/specs/2026-10-31-image-edit-canvas-aspect-design.md)
      historisk plan/spec under docs/superpowers/, ingen required consumer i nagon inkluderad target
      0 traffar i genererad CMake-metadata

    file: docs/superpowers/specs/2026-10-31-image-edit-edits-route-design.md
    category: ours-only
    reason: DESIGN_DOC
    does: dokument; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 2bff1118a2f4a1fd (git show R:docs/superpowers/specs/2026-10-31-image-edit-edits-route-design.md)
      historisk plan/spec under docs/superpowers/, ingen required consumer i nagon inkluderad target
      0 traffar i genererad CMake-metadata

    file: docs/superpowers/specs/2026-10-31-image-edit-failure-taxonomy-design.md
    category: ours-only
    reason: DESIGN_DOC
    does: dokument; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 4a14e4de91cde9da (git show R:docs/superpowers/specs/2026-10-31-image-edit-failure-taxonomy-design.md)
      historisk plan/spec under docs/superpowers/, ingen required consumer i nagon inkluderad target
      0 traffar i genererad CMake-metadata

    file: docs/superpowers/specs/2026-10-31-image-edit-lanczos-resize-design.md
    category: ours-only
    reason: DESIGN_DOC
    does: dokument; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 cff54737160f6296 (git show R:docs/superpowers/specs/2026-10-31-image-edit-lanczos-resize-design.md)
      historisk plan/spec under docs/superpowers/, ingen required consumer i nagon inkluderad target
      0 traffar i genererad CMake-metadata

    file: docs/superpowers/specs/2026-10-31-image-edit-lora-design.md
    category: ours-only
    reason: DESIGN_DOC
    does: dokument; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 695e2da7c7e5914b (git show R:docs/superpowers/specs/2026-10-31-image-edit-lora-design.md)
      historisk plan/spec under docs/superpowers/, ingen required consumer i nagon inkluderad target
      0 traffar i genererad CMake-metadata

    file: docs/superpowers/specs/2026-10-31-image-edit-mrope-from-config-design.md
    category: ours-only
    reason: DESIGN_DOC
    does: dokument; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 f144b30e52e1d81a (git show R:docs/superpowers/specs/2026-10-31-image-edit-mrope-from-config-design.md)
      historisk plan/spec under docs/superpowers/, ingen required consumer i nagon inkluderad target
      0 traffar i genererad CMake-metadata

    file: docs/superpowers/specs/2026-10-31-image-edit-multi-reference-design.md
    category: ours-only
    reason: DESIGN_DOC
    does: dokument; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 90e984e5ecb1c1f7 (git show R:docs/superpowers/specs/2026-10-31-image-edit-multi-reference-design.md)
      historisk plan/spec under docs/superpowers/, ingen required consumer i nagon inkluderad target
      0 traffar i genererad CMake-metadata

    file: docs/superpowers/specs/2026-10-31-image-edit-operating-point-design.md
    category: ours-only
    reason: DESIGN_DOC
    does: dokument; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 46fda317d82755d2 (git show R:docs/superpowers/specs/2026-10-31-image-edit-operating-point-design.md)
      historisk plan/spec under docs/superpowers/, ingen required consumer i nagon inkluderad target
      0 traffar i genererad CMake-metadata

    file: docs/superpowers/specs/2026-10-31-image-edit-prefix-kv-cache-design.md
    category: ours-only
    reason: DESIGN_DOC
    does: dokument; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 0273a8f239e8180f (git show R:docs/superpowers/specs/2026-10-31-image-edit-prefix-kv-cache-design.md)
      historisk plan/spec under docs/superpowers/, ingen required consumer i nagon inkluderad target
      0 traffar i genererad CMake-metadata

    file: docs/superpowers/specs/2026-10-31-image-edit-prompt-admission-design.md
    category: ours-only
    reason: DESIGN_DOC
    does: dokument; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 e114e6fc114fae09 (git show R:docs/superpowers/specs/2026-10-31-image-edit-prompt-admission-design.md)
      historisk plan/spec under docs/superpowers/, ingen required consumer i nagon inkluderad target
      0 traffar i genererad CMake-metadata

    file: docs/superpowers/specs/2026-10-31-image-edit-prompt-enhancer-design.md
    category: ours-only
    reason: DESIGN_DOC
    does: dokument; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 3a5e3111a6fa8fc4 (git show R:docs/superpowers/specs/2026-10-31-image-edit-prompt-enhancer-design.md)
      historisk plan/spec under docs/superpowers/, ingen required consumer i nagon inkluderad target
      0 traffar i genererad CMake-metadata

    file: docs/superpowers/specs/2026-10-31-image-edit-qwen21-parity-roadmap.md
    category: ours-only
    reason: DESIGN_DOC
    does: dokument; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 e905b92384e4ae06 (git show R:docs/superpowers/specs/2026-10-31-image-edit-qwen21-parity-roadmap.md)
      historisk plan/spec under docs/superpowers/, ingen required consumer i nagon inkluderad target
      0 traffar i genererad CMake-metadata

    file: docs/superpowers/specs/2026-10-31-image-edit-seed-and-latent-seam-design.md
    category: ours-only
    reason: DESIGN_DOC
    does: dokument; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 f3300a15c2c05a9f (git show R:docs/superpowers/specs/2026-10-31-image-edit-seed-and-latent-seam-design.md)
      historisk plan/spec under docs/superpowers/, ingen required consumer i nagon inkluderad target
      0 traffar i genererad CMake-metadata

    file: docs/superpowers/specs/2026-10-31-image-edit-vae-alpha-channel-design.md
    category: ours-only
    reason: DESIGN_DOC
    does: dokument; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 57623cc7e2256b16 (git show R:docs/superpowers/specs/2026-10-31-image-edit-vae-alpha-channel-design.md)
      historisk plan/spec under docs/superpowers/, ingen required consumer i nagon inkluderad target
      0 traffar i genererad CMake-metadata

    file: docs/superpowers/specs/2026-11-05-image-admission-blindness-design.md
    category: ours-only
    reason: DESIGN_DOC
    does: dokument; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 b69e50d7aa6e9aee (git show R:docs/superpowers/specs/2026-11-05-image-admission-blindness-design.md)
      historisk plan/spec under docs/superpowers/, ingen required consumer i nagon inkluderad target
      0 traffar i genererad CMake-metadata

    file: docs/superpowers/specs/2026-11-14-image-family-plugin-design.md
    category: ours-only
    reason: DESIGN_DOC
    does: dokument; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 8a0e0918fab740b8 (git show R:docs/superpowers/specs/2026-11-14-image-family-plugin-design.md)
      historisk plan/spec under docs/superpowers/, ingen required consumer i nagon inkluderad target
      0 traffar i genererad CMake-metadata

    file: docs/superpowers/specs/2026-12-02-selective-dense-task-vector-design.md
    category: ours-only
    reason: DESIGN_DOC
    does: dokument; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 c349cd70b424c2de (git show R:docs/superpowers/specs/2026-12-02-selective-dense-task-vector-design.md)
      historisk plan/spec under docs/superpowers/, ingen required consumer i nagon inkluderad target
      0 traffar i genererad CMake-metadata

    file: docs/maintainer/fork-only-files.md
    category: ours-only
    reason: DESIGN_DOC
    does: dokument; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 5554253fba0227db (git show R:docs/maintainer/fork-only-files.md, matt 2026-12-29 -SHA-256 for den kommitterda blobben, inte for arbetstradet)
      manifest 3, det har manifestet: klassificeringsavtalet for de tillagda filerna, en dokumenttext som ingen bygger och ingen target konsumerar
      namns som grindens manifest av AGENTS.md, docs/README.md, tools/README.md, docs/maintainer/upstream-port.md, docs/maintainer/image-integration-points.md och tools/check_image_seams.py
      star INTE i docs/maintainer/image-lane.copy-set.json `files` (matt: de 222 posterna har 3 docs-vagar, inga av dem ar manifesten)
      0 traffar i genererad CMake-metadata

    file: docs/maintainer/fork-legs-in-upstream-files.md
    category: ours-only
    reason: DESIGN_DOC
    does: dokument; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 3b7a7a0f3e7e3b11 (git show R:docs/maintainer/fork-legs-in-upstream-files.md, matt 2026-12-29 -SHA-256 for den kommitterda blobben, inte for arbetstradet)
      manifest 2: avtalet om vara leg i uppstroms agda filer, en dokumenttext som ingen bygger och ingen target konsumerar
      namns som grindens manifest av AGENTS.md, docs/README.md, tools/README.md, docs/maintainer/upstream-port.md, docs/maintainer/image-integration-points.md, docs/maintainer/fork-only-files.md och tests/port/test_ours_only_gate.py
      star INTE i docs/maintainer/image-lane.copy-set.json `files` (matt: de 222 posterna har 3 docs-vagar, inga av dem ar manifesten)
      0 traffar i genererad CMake-metadata

    file: docs/maintainer/upstream-port.md
    category: ours-only
    reason: DESIGN_DOC
    does: dokument; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 2a7eb9ba99f9041c (git show R:docs/maintainer/upstream-port.md, matt 2026-12-29 -SHA-256 for den kommitterda blobben, inte for arbetstradet)
      runboken for uppstromsporten: proceduren med grindkommandon, matta tal och fallgropar, en dokumenttext som ingen bygger och ingen target konsumerar
      lankad som "Upstream port runbook" fran AGENTS.md sektionen `Uppstromsporter`, och namnd av docs/README.md, tools/README.md och tools/port_lane.ps1
      star INTE i docs/maintainer/image-lane.copy-set.json `files` (matt: de 222 posterna har 3 docs-vagar, inga av dem ar manifesten)
      0 traffar i genererad CMake-metadata

    file: docs/superpowers/plans/2026-12-28-image-host-pin-lease.md
    category: ours-only
    reason: DESIGN_DOC
    does: dokument; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 a6dea3e8d904b98d (git show R:docs/superpowers/plans/2026-12-28-image-host-pin-lease.md)
      aktiv plan/spec under docs/superpowers/ for image host-pin lease (plan 2026-12-28), ingen required consumer i nagon inkluderad target
      0 traffar i genererad CMake-metadata
      ingen fil i R namner 2026-12-28-image-host-pin-lease.md (matt med git grep -l pa filnamnet i hela R: 0 traffar bortom fila egen)

    file: infernix-prefix-cache-ssd-hybrid-implementation-plan.md
    category: ours-only
    reason: DESIGN_DOC
    does: dokument; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 4bd759add56d4e0e (git show R:infernix-prefix-cache-ssd-hybrid-implementation-plan.md)
      fortidaig implementeringsplan i rotfilen, ingen required consumer
      ingen fil i R namner infernix-prefix-cache-ssd-hybrid-implementation-plan.md som en operativ ingang

    file: docs/research/2026-11-14-image-plugin-grok-review-verified.md
    category: ours-only
    reason: RESEARCH_NOTE
    does: dokument; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 8df63fbede40abd0 (git show R:docs/research/2026-11-14-image-plugin-grok-review-verified.md)
      researchmaterial under docs/research/, ingen required consumer
      0 traffar i genererad CMake-metadata

    file: docs/research/2026-11-24-image-edit-port-assessment.md
    category: ours-only
    reason: RESEARCH_NOTE
    does: dokument; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 e90c6e776dd2bdd3 (git show R:docs/research/2026-11-24-image-edit-port-assessment.md)
      researchmaterial under docs/research/, ingen required consumer
      0 traffar i genererad CMake-metadata

    file: docs/research/2026-11-24-image-port-cheap-wins.md
    category: ours-only
    reason: RESEARCH_NOTE
    does: dokument; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 3984a819c5c96aba (git show R:docs/research/2026-11-24-image-port-cheap-wins.md)
      researchmaterial under docs/research/, ingen required consumer
      0 traffar i genererad CMake-metadata

    file: docs/research/2026-11-29-image-lane-open-defects.md
    category: ours-only
    reason: RESEARCH_NOTE
    does: dokument; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 8424cf2dc7bb40c5 (git show R:docs/research/2026-11-29-image-lane-open-defects.md)
      researchmaterial under docs/research/, ingen required consumer
      0 traffar i genererad CMake-metadata

    file: docs/research/2026-12-05-looped-qwen-flash-next.md
    category: ours-only
    reason: RESEARCH_NOTE
    does: dokument; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 b382cbf0f287a11a (git show R:docs/research/2026-12-05-looped-qwen-flash-next.md)
      researchmaterial under docs/research/, ingen required consumer
      0 traffar i genererad CMake-metadata

    file: image-spike/_2k_serve.bat
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: bat-omslag; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 eba2f938cd281d0a (git show R:image-spike/_2k_serve.bat)
      0 filer utanfor image-spike/ namner _2k_serve.bat (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/_build_serve_p25.ps1
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: PowerShell-skript; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 1d491c318b2cca42 (git show R:image-spike/_build_serve_p25.ps1)
      0 filer utanfor image-spike/ namner _build_serve_p25.ps1 (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/_bundleA_restore.bat
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: bat-omslag; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 c1b2897cada957e9 (git show R:image-spike/_bundleA_restore.bat)
      0 filer utanfor image-spike/ namner _bundleA_restore.bat (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/_chat_edit.ps1
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: PowerShell-skript; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 298bdf7f2f14f275 (git show R:image-spike/_chat_edit.ps1)
      0 filer utanfor image-spike/ namner _chat_edit.ps1 (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/_check_deploy_url.ps1
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: PowerShell-skript; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 73b2703fb39001c2 (git show R:image-spike/_check_deploy_url.ps1)
      0 filer utanfor image-spike/ namner _check_deploy_url.ps1 (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/_check_step8e.ps1
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: PowerShell-skript; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 d41ba130bf560948 (git show R:image-spike/_check_step8e.ps1)
      0 filer utanfor image-spike/ namner _check_step8e.ps1 (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/_check_step8e_nvfp4.ps1
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: PowerShell-skript; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 61c1de8805dfb4ed (git show R:image-spike/_check_step8e_nvfp4.ps1)
      0 filer utanfor image-spike/ namner _check_step8e_nvfp4.ps1 (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/_d2_probe.json
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: JSON-data; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 a3274292b9dec3b1 (git show R:image-spike/_d2_probe.json)
      0 filer utanfor image-spike/ namner _d2_probe.json (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/_d2_probe_resp.json
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: JSON-data; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 52ff4c02a7310251 (git show R:image-spike/_d2_probe_resp.json)
      0 filer utanfor image-spike/ namner _d2_probe_resp.json (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/_deepstack_restore.bat
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: bat-omslag; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 8e8f9f1bd5410b1e (git show R:image-spike/_deepstack_restore.bat)
      0 filer utanfor image-spike/ namner _deepstack_restore.bat (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/_deepstack_run.bat
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: bat-omslag; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 04b9e216a6a00b5b (git show R:image-spike/_deepstack_run.bat)
      0 filer utanfor image-spike/ namner _deepstack_run.bat (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/_deploy_serve_p25.ps1
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: PowerShell-skript; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 55e10ac49b7b2a63 (git show R:image-spike/_deploy_serve_p25.ps1)
      0 filer utanfor image-spike/ namner _deploy_serve_p25.ps1 (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/_deploy_url_restore.bat
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: bat-omslag; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 cb47abb0efab264c (git show R:image-spike/_deploy_url_restore.bat)
      0 filer utanfor image-spike/ namner _deploy_url_restore.bat (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/_deploy_url_serve.bat
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: bat-omslag; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 8a8d9c77329d0e2e (git show R:image-spike/_deploy_url_serve.bat)
      0 filer utanfor image-spike/ namner _deploy_url_serve.bat (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/_diag2_serve.bat
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: bat-omslag; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 eba2f938cd281d0a (git show R:image-spike/_diag2_serve.bat)
      0 filer utanfor image-spike/ namner _diag2_serve.bat (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/_diag_serve.bat
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: bat-omslag; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 eba2f938cd281d0a (git show R:image-spike/_diag_serve.bat)
      0 filer utanfor image-spike/ namner _diag_serve.bat (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/_edit_prompt_restore.bat
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: bat-omslag; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 f5cff2e4fea2bcca (git show R:image-spike/_edit_prompt_restore.bat)
      0 filer utanfor image-spike/ namner _edit_prompt_restore.bat (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/_edit_prompt_run.bat
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: bat-omslag; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 aa4da33b2d2275ab (git show R:image-spike/_edit_prompt_run.bat)
      0 filer utanfor image-spike/ namner _edit_prompt_run.bat (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/_edit_wire_build.bat
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: bat-omslag; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 ad98929c0479c578 (git show R:image-spike/_edit_wire_build.bat)
      0 filer utanfor image-spike/ namner _edit_wire_build.bat (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/_facepaste.py
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: Python-verktyg; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 42051480d611b057 (git show R:image-spike/_facepaste.py)
      0 filer utanfor image-spike/ namner _facepaste.py (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/_fixnow_serve.bat
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: bat-omslag; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 14e91cbfe4a9c2a8 (git show R:image-spike/_fixnow_serve.bat)
      0 filer utanfor image-spike/ namner _fixnow_serve.bat (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/_fp32fed_restore.bat
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: bat-omslag; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 3f8e9e3b240d0e75 (git show R:image-spike/_fp32fed_restore.bat)
      0 filer utanfor image-spike/ namner _fp32fed_restore.bat (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/_fp32fed_run.bat
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: bat-omslag; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 fb0fc42ffe331367 (git show R:image-spike/_fp32fed_run.bat)
      0 filer utanfor image-spike/ namner _fp32fed_run.bat (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/_grid.py
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: Python-verktyg; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 6a4eb316344677a7 (git show R:image-spike/_grid.py)
      0 filer utanfor image-spike/ namner _grid.py (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/_kf_serve.bat
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: bat-omslag; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 eba2f938cd281d0a (git show R:image-spike/_kf_serve.bat)
      0 filer utanfor image-spike/ namner _kf_serve.bat (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/_list_visual.py
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: Python-verktyg; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 003dd8d0697cad87 (git show R:image-spike/_list_visual.py)
      0 filer utanfor image-spike/ namner _list_visual.py (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/_m4_curve_restore.bat
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: bat-omslag; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 ca03366657a44b94 (git show R:image-spike/_m4_curve_restore.bat)
      0 filer utanfor image-spike/ namner _m4_curve_restore.bat (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/_m4_curve_run.bat
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: bat-omslag; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 fc1a994d11734d8b (git show R:image-spike/_m4_curve_run.bat)
      0 filer utanfor image-spike/ namner _m4_curve_run.bat (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/_m4_m9_restore.bat
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: bat-omslag; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 f255a42fe47cef75 (git show R:image-spike/_m4_m9_restore.bat)
      0 filer utanfor image-spike/ namner _m4_m9_restore.bat (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/_m4_m9_run.bat
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: bat-omslag; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 fde971e89cce1f8e (git show R:image-spike/_m4_m9_run.bat)
      0 filer utanfor image-spike/ namner _m4_m9_run.bat (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/_merge_host_verify.bat
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: bat-omslag; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 d1eaef5e5406656c (git show R:image-spike/_merge_host_verify.bat)
      0 filer utanfor image-spike/ namner _merge_host_verify.bat (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/_merged_gate_restore.bat
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: bat-omslag; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 740365469c8b339b (git show R:image-spike/_merged_gate_restore.bat)
      0 filer utanfor image-spike/ namner _merged_gate_restore.bat (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/_merged_gate_run.bat
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: bat-omslag; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 d717ebff37c1c199 (git show R:image-spike/_merged_gate_run.bat)
      0 filer utanfor image-spike/ namner _merged_gate_run.bat (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/_owl_edit.ps1
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: PowerShell-skript; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 0b7dc09c55dff99a (git show R:image-spike/_owl_edit.ps1)
      0 filer utanfor image-spike/ namner _owl_edit.ps1 (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/_owl_prepare.py
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: Python-verktyg; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 31a655f02a2b2bb6 (git show R:image-spike/_owl_prepare.py)
      0 filer utanfor image-spike/ namner _owl_prepare.py (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/_p20_paste.py
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: Python-verktyg; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 1a572222701e4a65 (git show R:image-spike/_p20_paste.py)
      0 filer utanfor image-spike/ namner _p20_paste.py (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/_p20_swap.py
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: Python-verktyg; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 5f473c0a86657f7f (git show R:image-spike/_p20_swap.py)
      0 filer utanfor image-spike/ namner _p20_swap.py (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/_p20_sweep.ps1
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: PowerShell-skript; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 d7f17b56b6df30f0 (git show R:image-spike/_p20_sweep.ps1)
      0 filer utanfor image-spike/ namner _p20_sweep.ps1 (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/_p21_sweep.ps1
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: PowerShell-skript; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 c28452838907a120 (git show R:image-spike/_p21_sweep.ps1)
      0 filer utanfor image-spike/ namner _p21_sweep.ps1 (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/_p21_up.py
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: Python-verktyg; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 d1f1f76b1f6e1409 (git show R:image-spike/_p21_up.py)
      0 filer utanfor image-spike/ namner _p21_up.py (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/_pe_census.ps1
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: PowerShell-skript; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 7e4b461c5d518f04 (git show R:image-spike/_pe_census.ps1)
      0 filer utanfor image-spike/ namner _pe_census.ps1 (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/_pf_serve.bat
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: bat-omslag; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 eba2f938cd281d0a (git show R:image-spike/_pf_serve.bat)
      0 filer utanfor image-spike/ namner _pf_serve.bat (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/_portrait_look_build.bat
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: bat-omslag; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 bcd146f0f650ec1a (git show R:image-spike/_portrait_look_build.bat)
      0 filer utanfor image-spike/ namner _portrait_look_build.bat (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/_portrait_look_restore.bat
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: bat-omslag; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 45809b55a16e83e2 (git show R:image-spike/_portrait_look_restore.bat)
      0 filer utanfor image-spike/ namner _portrait_look_restore.bat (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/_portrait_look_run.bat
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: bat-omslag; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 e2ab73a814bba935 (git show R:image-spike/_portrait_look_run.bat)
      0 filer utanfor image-spike/ namner _portrait_look_run.bat (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/_ppl_ab_restore.bat
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: bat-omslag; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 776902ffcae1429b (git show R:image-spike/_ppl_ab_restore.bat)
      0 filer utanfor image-spike/ namner _ppl_ab_restore.bat (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/_ppl_ab_run.bat
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: bat-omslag; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 5b2a21acf2e5b72d (git show R:image-spike/_ppl_ab_run.bat)
      0 filer utanfor image-spike/ namner _ppl_ab_run.bat (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/_ppl_paths_check.ps1
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: PowerShell-skript; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 828cf33744dbf3a5 (git show R:image-spike/_ppl_paths_check.ps1)
      0 filer utanfor image-spike/ namner _ppl_paths_check.ps1 (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/_pr28_build_test.bat
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: bat-omslag; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 6192741a92dc597b (git show R:image-spike/_pr28_build_test.bat)
      0 filer utanfor image-spike/ namner _pr28_build_test.bat (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/_pr35_build_test.bat
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: bat-omslag; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 b8fee6e442724b5b (git show R:image-spike/_pr35_build_test.bat)
      0 filer utanfor image-spike/ namner _pr35_build_test.bat (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/_pr36_build_test.bat
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: bat-omslag; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 310439c63e5ed214 (git show R:image-spike/_pr36_build_test.bat)
      0 filer utanfor image-spike/ namner _pr36_build_test.bat (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/_prefill_fix_restore.bat
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: bat-omslag; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 31a88f8c24fe5feb (git show R:image-spike/_prefill_fix_restore.bat)
      0 filer utanfor image-spike/ namner _prefill_fix_restore.bat (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/_prefill_fix_serve.bat
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: bat-omslag; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 87e7710bb06cd6c7 (git show R:image-spike/_prefill_fix_serve.bat)
      0 filer utanfor image-spike/ namner _prefill_fix_serve.bat (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/_probe_self_generate.py
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: Python-verktyg; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 4007d6c831b6ad98 (git show R:image-spike/_probe_self_generate.py)
      0 filer utanfor image-spike/ namner _probe_self_generate.py (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/_probe_vague.out.txt
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: textdata; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 8b8d4392941b043e (git show R:image-spike/_probe_vague.out.txt)
      0 filer utanfor image-spike/ namner _probe_vague.out.txt (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/_probe_vague.py
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: Python-verktyg; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 728dfbc3499ce9bb (git show R:image-spike/_probe_vague.py)
      0 filer utanfor image-spike/ namner _probe_vague.py (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/_probe_vision_self.out.txt
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: textdata; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 2dd1488be95ad6ac (git show R:image-spike/_probe_vision_self.out.txt)
      0 filer utanfor image-spike/ namner _probe_vision_self.out.txt (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/_probe_vision_self.py
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: Python-verktyg; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 01762311119c6b16 (git show R:image-spike/_probe_vision_self.py)
      0 filer utanfor image-spike/ namner _probe_vision_self.py (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/_prs_prebuild.bat
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: bat-omslag; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 d09ac63986e3353b (git show R:image-spike/_prs_prebuild.bat)
      0 filer utanfor image-spike/ namner _prs_prebuild.bat (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/_ps1_syntax_check.ps1
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: PowerShell-skript; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 ada075b415aff544 (git show R:image-spike/_ps1_syntax_check.ps1)
      0 filer utanfor image-spike/ namner _ps1_syntax_check.ps1 (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/_psparse.ps1
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: PowerShell-skript; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 68df7428893a4257 (git show R:image-spike/_psparse.ps1)
      0 filer utanfor image-spike/ namner _psparse.ps1 (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/_rebaseCert_restore.bat
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: bat-omslag; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 4f5319b1ebdbf7ff (git show R:image-spike/_rebaseCert_restore.bat)
      0 filer utanfor image-spike/ namner _rebaseCert_restore.bat (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/_rebase_cert2.bat
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: bat-omslag; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 f52d8c821ec0bc90 (git show R:image-spike/_rebase_cert2.bat)
      0 filer utanfor image-spike/ namner _rebase_cert2.bat (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/_rebase_cert3.bat
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: bat-omslag; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 49791e351d10dd9b (git show R:image-spike/_rebase_cert3.bat)
      0 filer utanfor image-spike/ namner _rebase_cert3.bat (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/_rebase_precompile.bat
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: bat-omslag; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 a737d9efb3a93226 (git show R:image-spike/_rebase_precompile.bat)
      0 filer utanfor image-spike/ namner _rebase_precompile.bat (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/_rebase_precompile2.bat
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: bat-omslag; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 7072593e20c80cbe (git show R:image-spike/_rebase_precompile2.bat)
      0 filer utanfor image-spike/ namner _rebase_precompile2.bat (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/_rebase_qdeadline_window.bat
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: bat-omslag; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 86bf77b102d53150 (git show R:image-spike/_rebase_qdeadline_window.bat)
      0 filer utanfor image-spike/ namner _rebase_qdeadline_window.bat (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/_rebase_queuedeadline_build.bat
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: bat-omslag; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 239b5af265a1b207 (git show R:image-spike/_rebase_queuedeadline_build.bat)
      0 filer utanfor image-spike/ namner _rebase_queuedeadline_build.bat (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/_rebase_routetrace_build.bat
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: bat-omslag; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 1cf5c6cb0ce1525e (git show R:image-spike/_rebase_routetrace_build.bat)
      0 filer utanfor image-spike/ namner _rebase_routetrace_build.bat (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/_ref_behave_restore.bat
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: bat-omslag; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 0ae50586b03809cb (git show R:image-spike/_ref_behave_restore.bat)
      0 filer utanfor image-spike/ namner _ref_behave_restore.bat (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/_ref_behave_run.bat
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: bat-omslag; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 de4cd3c65add5dae (git show R:image-spike/_ref_behave_run.bat)
      0 filer utanfor image-spike/ namner _ref_behave_run.bat (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/_refimage_restore.bat
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: bat-omslag; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 ece65e0854656c6a (git show R:image-spike/_refimage_restore.bat)
      0 filer utanfor image-spike/ namner _refimage_restore.bat (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/_refimage_serve.bat
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: bat-omslag; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 92af1f97120f1a3c (git show R:image-spike/_refimage_serve.bat)
      0 filer utanfor image-spike/ namner _refimage_serve.bat (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/_refimage_ship_build_test.bat
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: bat-omslag; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 7c6d199957ce58b2 (git show R:image-spike/_refimage_ship_build_test.bat)
      0 filer utanfor image-spike/ namner _refimage_ship_build_test.bat (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/_repro_back.bat
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: bat-omslag; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 19dca8aaa5163178 (git show R:image-spike/_repro_back.bat)
      0 filer utanfor image-spike/ namner _repro_back.bat (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/_repro_serve.bat
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: bat-omslag; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 14e1ca66f9f8f1bc (git show R:image-spike/_repro_serve.bat)
      0 filer utanfor image-spike/ namner _repro_serve.bat (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/_runtests_chatimage.ps1
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: PowerShell-skript; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 4276796ea686198a (git show R:image-spike/_runtests_chatimage.ps1)
      0 filer utanfor image-spike/ namner _runtests_chatimage.ps1 (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/_runtests_igs_p24.ps1
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: PowerShell-skript; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 0c9ee835f84cfa37 (git show R:image-spike/_runtests_igs_p24.ps1)
      0 filer utanfor image-spike/ namner _runtests_igs_p24.ps1 (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/_serve_build.bat
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: bat-omslag; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 6c5ea764a13b25df (git show R:image-spike/_serve_build.bat)
      0 filer utanfor image-spike/ namner _serve_build.bat (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/_serve_swap_run.bat
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: bat-omslag; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 397c858a0dfca640 (git show R:image-spike/_serve_swap_run.bat)
      0 filer utanfor image-spike/ namner _serve_swap_run.bat (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/_shield.bat
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: bat-omslag; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 9b3f8d1806696ae2 (git show R:image-spike/_shield.bat)
      0 filer utanfor image-spike/ namner _shield.bat (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/_skinny_restore.bat
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: bat-omslag; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 03cc7c67c334eb6e (git show R:image-spike/_skinny_restore.bat)
      0 filer utanfor image-spike/ namner _skinny_restore.bat (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/_skinny_run.bat
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: bat-omslag; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 5e2126437092b75b (git show R:image-spike/_skinny_run.bat)
      0 filer utanfor image-spike/ namner _skinny_run.bat (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/_stageBenchP2_restore.bat
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: bat-omslag; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 fe5bf68cdc86078e (git show R:image-spike/_stageBenchP2_restore.bat)
      0 filer utanfor image-spike/ namner _stageBenchP2_restore.bat (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/_stageBenchP2_run_A_full_overlap.bat
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: bat-omslag; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 2fa9769bcece2ee3 (git show R:image-spike/_stageBenchP2_run_A_full_overlap.bat)
      0 filer utanfor image-spike/ namner _stageBenchP2_run_A_full_overlap.bat (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/_stageBenchP2_run_B_serialized_overlap0.bat
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: bat-omslag; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 e1f5a34ba24ad28d (git show R:image-spike/_stageBenchP2_run_B_serialized_overlap0.bat)
      0 filer utanfor image-spike/ namner _stageBenchP2_run_B_serialized_overlap0.bat (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/_stageBenchP2_run_C_writecombined.bat
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: bat-omslag; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 fe557a8b3b23585f (git show R:image-spike/_stageBenchP2_run_C_writecombined.bat)
      0 filer utanfor image-spike/ namner _stageBenchP2_run_C_writecombined.bat (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/_stageBench_restore.bat
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: bat-omslag; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 c81ff30f3f045458 (git show R:image-spike/_stageBench_restore.bat)
      0 filer utanfor image-spike/ namner _stageBench_restore.bat (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/_stageBench_run.bat
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: bat-omslag; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 47216aca794e1cbf (git show R:image-spike/_stageBench_run.bat)
      0 filer utanfor image-spike/ namner _stageBench_run.bat (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/_steps_serve.bat
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: bat-omslag; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 eba2f938cd281d0a (git show R:image-spike/_steps_serve.bat)
      0 filer utanfor image-spike/ namner _steps_serve.bat (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/_swap.ps1
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: PowerShell-skript; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 26784f945db2c917 (git show R:image-spike/_swap.ps1)
      0 filer utanfor image-spike/ namner _swap.ps1 (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/_swap_line_check.ps1
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: PowerShell-skript; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 bbd31d0c1096fd47 (git show R:image-spike/_swap_line_check.ps1)
      0 filer utanfor image-spike/ namner _swap_line_check.ps1 (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/_task6_serve.bat
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: bat-omslag; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 2596205e6373eefe (git show R:image-spike/_task6_serve.bat)
      0 filer utanfor image-spike/ namner _task6_serve.bat (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/_vision_restore.bat
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: bat-omslag; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 f6acb4ac5b568112 (git show R:image-spike/_vision_restore.bat)
      0 filer utanfor image-spike/ namner _vision_restore.bat (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/_vision_run.bat
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: bat-omslag; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 4cae075c11acde4c (git show R:image-spike/_vision_run.bat)
      0 filer utanfor image-spike/ namner _vision_run.bat (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/_yield_serve.bat
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: bat-omslag; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 eba2f938cd281d0a (git show R:image-spike/_yield_serve.bat)
      0 filer utanfor image-spike/ namner _yield_serve.bat (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/_yieldfix_restore.bat
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: bat-omslag; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 6216c8cd43147a74 (git show R:image-spike/_yieldfix_restore.bat)
      0 filer utanfor image-spike/ namner _yieldfix_restore.bat (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/_yieldfix_serve.bat
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: bat-omslag; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 c819434211d0c699 (git show R:image-spike/_yieldfix_serve.bat)
      0 filer utanfor image-spike/ namner _yieldfix_serve.bat (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/blackout_2k.ps1
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: PowerShell-skript; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 7dd43a2a083e8739 (git show R:image-spike/blackout_2k.ps1)
      0 filer utanfor image-spike/ namner blackout_2k.ps1 (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/blackout_deepstack.ps1
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: PowerShell-skript; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 95b72ac4c2032fab (git show R:image-spike/blackout_deepstack.ps1)
      0 filer utanfor image-spike/ namner blackout_deepstack.ps1 (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/blackout_deploy_url.ps1
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: PowerShell-skript; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 445610f9e174f53f (git show R:image-spike/blackout_deploy_url.ps1)
      0 filer utanfor image-spike/ namner blackout_deploy_url.ps1 (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/blackout_diag.ps1
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: PowerShell-skript; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 f83ed8752e55979c (git show R:image-spike/blackout_diag.ps1)
      0 filer utanfor image-spike/ namner blackout_diag.ps1 (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/blackout_diag2.ps1
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: PowerShell-skript; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 37e30c07cf370ec2 (git show R:image-spike/blackout_diag2.ps1)
      0 filer utanfor image-spike/ namner blackout_diag2.ps1 (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/blackout_edit_prompt.ps1
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: PowerShell-skript; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 2bf1a004ebb945f2 (git show R:image-spike/blackout_edit_prompt.ps1)
      0 filer utanfor image-spike/ namner blackout_edit_prompt.ps1 (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/blackout_kingfisher.ps1
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: PowerShell-skript; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 57902f977796f1f5 (git show R:image-spike/blackout_kingfisher.ps1)
      0 filer utanfor image-spike/ namner blackout_kingfisher.ps1 (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/blackout_m4_curve.ps1
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: PowerShell-skript; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 02c3f56f84e5f6c7 (git show R:image-spike/blackout_m4_curve.ps1)
      0 filer utanfor image-spike/ namner blackout_m4_curve.ps1 (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/blackout_m4_m9.ps1
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: PowerShell-skript; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 171e1f42b6f43743 (git show R:image-spike/blackout_m4_m9.ps1)
      0 filer utanfor image-spike/ namner blackout_m4_m9.ps1 (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/blackout_merged_gate.ps1
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: PowerShell-skript; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 03bebb63ff41fc52 (git show R:image-spike/blackout_merged_gate.ps1)
      0 filer utanfor image-spike/ namner blackout_merged_gate.ps1 (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/blackout_portrait_look.ps1
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: PowerShell-skript; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 72bd4975909fbfe5 (git show R:image-spike/blackout_portrait_look.ps1)
      0 filer utanfor image-spike/ namner blackout_portrait_look.ps1 (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/blackout_ppl_ab.ps1
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: PowerShell-skript; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 77c059b3a12ca511 (git show R:image-spike/blackout_ppl_ab.ps1)
      0 filer utanfor image-spike/ namner blackout_ppl_ab.ps1 (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/blackout_prefill_fix.ps1
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: PowerShell-skript; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 813291147303bd56 (git show R:image-spike/blackout_prefill_fix.ps1)
      0 filer utanfor image-spike/ namner blackout_prefill_fix.ps1 (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/blackout_queue_deadline.ps1
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: PowerShell-skript; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 6eea5ed22064e945 (git show R:image-spike/blackout_queue_deadline.ps1)
      0 filer utanfor image-spike/ namner blackout_queue_deadline.ps1 (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/blackout_rebase_cert.ps1
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: PowerShell-skript; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 fb847bbb1ac9ed4b (git show R:image-spike/blackout_rebase_cert.ps1)
      0 filer utanfor image-spike/ namner blackout_rebase_cert.ps1 (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/blackout_ref_behave.ps1
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: PowerShell-skript; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 0286aba032ab5a69 (git show R:image-spike/blackout_ref_behave.ps1)
      0 filer utanfor image-spike/ namner blackout_ref_behave.ps1 (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/blackout_refimage.ps1
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: PowerShell-skript; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 33e94c0cfabf3971 (git show R:image-spike/blackout_refimage.ps1)
      0 filer utanfor image-spike/ namner blackout_refimage.ps1 (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/blackout_serve_swap.ps1
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: PowerShell-skript; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 7646712eefceb935 (git show R:image-spike/blackout_serve_swap.ps1)
      0 filer utanfor image-spike/ namner blackout_serve_swap.ps1 (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/blackout_skinny.ps1
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: PowerShell-skript; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 0a771b3c3cb9694a (git show R:image-spike/blackout_skinny.ps1)
      0 filer utanfor image-spike/ namner blackout_skinny.ps1 (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/blackout_stage_bench.ps1
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: PowerShell-skript; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 a3525417e0445ced (git show R:image-spike/blackout_stage_bench.ps1)
      0 filer utanfor image-spike/ namner blackout_stage_bench.ps1 (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/blackout_stage_bench_phase2.ps1
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: PowerShell-skript; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 6f4874d437c756fa (git show R:image-spike/blackout_stage_bench_phase2.ps1)
      0 filer utanfor image-spike/ namner blackout_stage_bench_phase2.ps1 (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/blackout_step8d2_test.ps1
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: PowerShell-skript; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 7471bdb99a7130cf (git show R:image-spike/blackout_step8d2_test.ps1)
      0 filer utanfor image-spike/ namner blackout_step8d2_test.ps1 (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/blackout_step8d3_test.ps1
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: PowerShell-skript; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 4094549f1e27eff6 (git show R:image-spike/blackout_step8d3_test.ps1)
      0 filer utanfor image-spike/ namner blackout_step8d3_test.ps1 (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/blackout_step8d4_test.ps1
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: PowerShell-skript; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 e0e481ca1dce1612 (git show R:image-spike/blackout_step8d4_test.ps1)
      0 filer utanfor image-spike/ namner blackout_step8d4_test.ps1 (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/blackout_step8e_nvfp4.ps1
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: PowerShell-skript; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 4c3afc73f0f549be (git show R:image-spike/blackout_step8e_nvfp4.ps1)
      0 filer utanfor image-spike/ namner blackout_step8e_nvfp4.ps1 (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/blackout_step8e_rollout.ps1
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: PowerShell-skript; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 b68e5f601163f573 (git show R:image-spike/blackout_step8e_rollout.ps1)
      0 filer utanfor image-spike/ namner blackout_step8e_rollout.ps1 (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/blackout_steps.ps1
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: PowerShell-skript; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 8c34d5ec7aa50bc0 (git show R:image-spike/blackout_steps.ps1)
      0 filer utanfor image-spike/ namner blackout_steps.ps1 (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/blackout_task6.ps1
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: PowerShell-skript; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 563ec79a250a6d79 (git show R:image-spike/blackout_task6.ps1)
      0 filer utanfor image-spike/ namner blackout_task6.ps1 (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/blackout_text_fp32fed.ps1
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: PowerShell-skript; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 26b3cce84770a65d (git show R:image-spike/blackout_text_fp32fed.ps1)
      0 filer utanfor image-spike/ namner blackout_text_fp32fed.ps1 (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/blackout_vision.ps1
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: PowerShell-skript; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 c030348a068cbc33 (git show R:image-spike/blackout_vision.ps1)
      0 filer utanfor image-spike/ namner blackout_vision.ps1 (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/blackout_yieldfix.ps1
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: PowerShell-skript; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 7408493df6c6a3e1 (git show R:image-spike/blackout_yieldfix.ps1)
      0 filer utanfor image-spike/ namner blackout_yieldfix.ps1 (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/build_all_fas2.ps1
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: PowerShell-skript; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 152a0120c538fd4e (git show R:image-spike/build_all_fas2.ps1)
      0 filer utanfor image-spike/ namner build_all_fas2.ps1 (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/build_deadline_cert.ps1
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: PowerShell-skript; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 17a118b6d675c76f (git show R:image-spike/build_deadline_cert.ps1)
      0 filer utanfor image-spike/ namner build_deadline_cert.ps1 (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/build_enc_ops_test.bat
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: bat-omslag; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 1f6e7fd2528501de (git show R:image-spike/build_enc_ops_test.bat)
      0 filer utanfor image-spike/ namner build_enc_ops_test.bat (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/build_encode_tests.bat
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: bat-omslag; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 e20dcbbfadee87dc (git show R:image-spike/build_encode_tests.bat)
      0 filer utanfor image-spike/ namner build_encode_tests.bat (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/build_runtime_lib.bat
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: bat-omslag; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 adb199169c41b1a6 (git show R:image-spike/build_runtime_lib.bat)
      0 filer utanfor image-spike/ namner build_runtime_lib.bat (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/build_serve_release.ps1
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: PowerShell-skript; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 7289bad0071e60da (git show R:image-spike/build_serve_release.ps1)
      0 filer utanfor image-spike/ namner build_serve_release.ps1 (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/check_serve_crashes.ps1
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: PowerShell-skript; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 703f3f5a7ae83ab8 (git show R:image-spike/check_serve_crashes.ps1)
      0 filer utanfor image-spike/ namner check_serve_crashes.ps1 (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/cycle_flashnext_yield.ps1
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: PowerShell-skript; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 1471d42ad712c5fb (git show R:image-spike/cycle_flashnext_yield.ps1)
      0 filer utanfor image-spike/ namner cycle_flashnext_yield.ps1 (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/deploy_prefill_fix_now.ps1
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: PowerShell-skript; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 252be8dc48fb027c (git show R:image-spike/deploy_prefill_fix_now.ps1)
      0 filer utanfor image-spike/ namner deploy_prefill_fix_now.ps1 (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/exact_prompts.json
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: JSON-data; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 e215529fd4037054 (git show R:image-spike/exact_prompts.json)
      0 filer utanfor image-spike/ namner exact_prompts.json (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/gen_cfg.ps1
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: PowerShell-skript; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 91338fac8af6f7bb (git show R:image-spike/gen_cfg.ps1)
      0 filer utanfor image-spike/ namner gen_cfg.ps1 (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/gen_chat_auto.ps1
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: PowerShell-skript; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 43c20113635a2cfa (git show R:image-spike/gen_chat_auto.ps1)
      0 filer utanfor image-spike/ namner gen_chat_auto.ps1 (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/gen_image.py
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: Python-verktyg; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 76b365086e9be033 (git show R:image-spike/gen_image.py)
      0 filer utanfor image-spike/ namner gen_image.py (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/gen_katt.ps1
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: PowerShell-skript; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 584839b12593c0b9 (git show R:image-spike/gen_katt.ps1)
      0 filer utanfor image-spike/ namner gen_katt.ps1 (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/gen_prompt.ps1
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: PowerShell-skript; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 376d001e4004c8b4 (git show R:image-spike/gen_prompt.ps1)
      0 filer utanfor image-spike/ namner gen_prompt.ps1 (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/gen_refimage.ps1
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: PowerShell-skript; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 4f5228f6c8918fe6 (git show R:image-spike/gen_refimage.ps1)
      0 filer utanfor image-spike/ namner gen_refimage.ps1 (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/rebuild_and_gate.bat
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: bat-omslag; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 753b69cde20b4c03 (git show R:image-spike/rebuild_and_gate.bat)
      0 filer utanfor image-spike/ namner rebuild_and_gate.bat (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/repro_interlude_admission.ps1
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: PowerShell-skript; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 398355a4394f9812 (git show R:image-spike/repro_interlude_admission.ps1)
      0 filer utanfor image-spike/ namner repro_interlude_admission.ps1 (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/resp_2k.json
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: JSON-data; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 ebf5f00fe735cc7a (git show R:image-spike/resp_2k.json)
      0 filer utanfor image-spike/ namner resp_2k.json (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/rollback_task6.ps1
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: PowerShell-skript; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 ce032c51090e695b (git show R:image-spike/rollback_task6.ps1)
      0 filer utanfor image-spike/ namner rollback_task6.ps1 (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/run_blackout_2k.bat
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: bat-omslag; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 5a3d41b8f6027b25 (git show R:image-spike/run_blackout_2k.bat)
      0 filer utanfor image-spike/ namner run_blackout_2k.bat (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/run_blackout_8d2.bat
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: bat-omslag; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 26bf951fbcad81cb (git show R:image-spike/run_blackout_8d2.bat)
      0 filer utanfor image-spike/ namner run_blackout_8d2.bat (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/run_blackout_8d3.bat
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: bat-omslag; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 7e181d4a5848fd02 (git show R:image-spike/run_blackout_8d3.bat)
      0 filer utanfor image-spike/ namner run_blackout_8d3.bat (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/run_blackout_8d4.bat
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: bat-omslag; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 8758ce2966c98d94 (git show R:image-spike/run_blackout_8d4.bat)
      0 filer utanfor image-spike/ namner run_blackout_8d4.bat (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/run_blackout_8e.bat
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: bat-omslag; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 fd42c06de19d45bd (git show R:image-spike/run_blackout_8e.bat)
      0 filer utanfor image-spike/ namner run_blackout_8e.bat (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/run_blackout_8e_nvfp4.bat
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: bat-omslag; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 0f5ab8a17db0ff00 (git show R:image-spike/run_blackout_8e_nvfp4.bat)
      0 filer utanfor image-spike/ namner run_blackout_8e_nvfp4.bat (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/run_blackout_deploy_url.bat
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: bat-omslag; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 7530048904c1ffc8 (git show R:image-spike/run_blackout_deploy_url.bat)
      0 filer utanfor image-spike/ namner run_blackout_deploy_url.bat (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/run_blackout_refimage.bat
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: bat-omslag; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 9aae50a155c4c502 (git show R:image-spike/run_blackout_refimage.bat)
      0 filer utanfor image-spike/ namner run_blackout_refimage.bat (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/run_blackout_steps.bat
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: bat-omslag; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 0c2f2a1d278ae23a (git show R:image-spike/run_blackout_steps.bat)
      0 filer utanfor image-spike/ namner run_blackout_steps.bat (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/run_blackout_yieldfix.bat
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: bat-omslag; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 43b70db95cf857fc (git show R:image-spike/run_blackout_yieldfix.bat)
      0 filer utanfor image-spike/ namner run_blackout_yieldfix.bat (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/run_cycle.bat
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: bat-omslag; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 fcbebe342496bdf6 (git show R:image-spike/run_cycle.bat)
      0 filer utanfor image-spike/ namner run_cycle.bat (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/run_diag.bat
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: bat-omslag; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 09d714c0b81450e9 (git show R:image-spike/run_diag.bat)
      0 filer utanfor image-spike/ namner run_diag.bat (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/run_diag2.bat
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: bat-omslag; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 dac73a863efb7ca9 (git show R:image-spike/run_diag2.bat)
      0 filer utanfor image-spike/ namner run_diag2.bat (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/run_enc_small_leg.bat
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: bat-omslag; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 0b492b5247f6e37b (git show R:image-spike/run_enc_small_leg.bat)
      0 filer utanfor image-spike/ namner run_enc_small_leg.bat (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/run_gate_test.bat
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: bat-omslag; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 aeb8a07f2fa97771 (git show R:image-spike/run_gate_test.bat)
      0 filer utanfor image-spike/ namner run_gate_test.bat (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/run_prefill_fix.bat
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: bat-omslag; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 7a25d7b0cf59a048 (git show R:image-spike/run_prefill_fix.bat)
      0 filer utanfor image-spike/ namner run_prefill_fix.bat (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/run_refprep_tests.bat
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: bat-omslag; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 f1d97b4b2c6a4e89 (git show R:image-spike/run_refprep_tests.bat)
      0 filer utanfor image-spike/ namner run_refprep_tests.bat (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/run_schema_test.bat
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: bat-omslag; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 c6e9c0b5431737b1 (git show R:image-spike/run_schema_test.bat)
      0 filer utanfor image-spike/ namner run_schema_test.bat (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/scan_endturn_context.py
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: Python-verktyg; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 dee2df4f5872b6ff (git show R:image-spike/scan_endturn_context.py)
      0 filer utanfor image-spike/ namner scan_endturn_context.py (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/scan_harness_events.py
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: Python-verktyg; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 3e2ad32fc72ba8f0 (git show R:image-spike/scan_harness_events.py)
      0 filer utanfor image-spike/ namner scan_harness_events.py (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/scan_pricelist_turns.py
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: Python-verktyg; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 c98f112e8e90f0dd (git show R:image-spike/scan_pricelist_turns.py)
      0 filer utanfor image-spike/ namner scan_pricelist_turns.py (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/scan_repeat_delivery.py
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: Python-verktyg; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 344bfc5941278f45 (git show R:image-spike/scan_repeat_delivery.py)
      0 filer utanfor image-spike/ namner scan_repeat_delivery.py (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/scan_retry_records.py
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: Python-verktyg; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 ea5a5cb4b3552f9b (git show R:image-spike/scan_retry_records.py)
      0 filer utanfor image-spike/ namner scan_retry_records.py (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/variance_cert_74.ps1
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: PowerShell-skript; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 bdf23eb6c70eb1d9 (git show R:image-spike/variance_cert_74.ps1)
      0 filer utanfor image-spike/ namner variance_cert_74.ps1 (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/window_gate.ps1
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: PowerShell-skript; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 db542674756c42c0 (git show R:image-spike/window_gate.ps1)
      0 filer utanfor image-spike/ namner window_gate.ps1 (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet

    file: image-spike/window_shield.ps1
    category: ours-only
    reason: SPIKE_EXPERIMENTAL
    does: PowerShell-skript; klassificerad per fil, inte per doman
      R: present, T: absent, F: absent; SHA-256 81a93ddc8286fb35 (git show R:image-spike/window_shield.ps1)
      0 filer utanfor image-spike/ namner window_shield.ps1 (git grep -l pa R)
      0 traffar i genererad CMake-metadata (435 project filer i build-windows/)
      ingen produktmotsvarighet i R per filstam
      fortidaigt experiment: maskinspecifika absoluta vagar och engangsloggar i filinnehallet
    file: src/models/qwen4_exp/config.h
    category: ours-only
    reason: KEEP_OURS_IN_MANIFEST_2
    does: uppstroms agd fil under forlaggets retired namn; flyttad ur inventariets rader 2026-12-14 (raden var `category: ours-only`, which a renamed upstream file is not)
      F: present :: F->ours 81/1 :: F->tag 0/157 :: T-motsvarighet src/models/qwen4/config.h :: git parerar den inte som rename (<50%); namnbytet foljer slakten
      SHA-256 av git show R:src/models/qwen4_exp/config.h = c9fa8d3712b5e53d038fd8da52b29a8ddcb3d3ac301bb8c1951f33759c098851
      posten som ager filen: manifest 2 `## Undantagna fran ankare` (keep-ours med SHA-256-identitet)

    file: src/models/qwen4_exp/execution/forward.cpp
    category: ours-only
    reason: KEEP_OURS_IN_MANIFEST_2
    does: uppstroms agd fil under forlaggets retired namn; flyttad ur inventariets rader 2026-12-14 (raden var `category: ours-only`, which a renamed upstream file is not)
      F: present :: F->ours 781/223 :: F->tag 0/785 :: T-motsvarighet src/models/qwen4/execution/forward.cpp :: git parerar den inte som rename (<50%); namnbytet foljer slakten
      SHA-256 av git show R:src/models/qwen4_exp/execution/forward.cpp = 5ca5751e5fc2f5ad3e25c03b88a57a605c618a4fa4ff013bc3346afae20f3441
      posten som ager filen: manifest 2 `## Undantagna fran ankare` (keep-ours med SHA-256-identitet)

    file: src/models/qwen4_exp/execution/forward.h
    category: ours-only
    reason: KEEP_OURS_IN_MANIFEST_2
    does: uppstroms agd fil under forlaggets retired namn; flyttad ur inventariets rader 2026-12-14 (raden var `category: ours-only`, which a renamed upstream file is not)
      F: present :: F->ours 155/21 :: F->tag 0/309 :: T-motsvarighet src/models/qwen4/execution/forward.h :: git parerar den inte som rename (<50%); namnbytet foljer slakten
      SHA-256 av git show R:src/models/qwen4_exp/execution/forward.h = d3d6313e80fdb0be395c6a3e21349ec555113e5dc8a4ee8db6d1a57f0247398d
      posten som ager filen: manifest 2 `## Undantagna fran ankare` (keep-ours med SHA-256-identitet)

    file: src/models/qwen4_exp/execution/parameters.cpp
    category: ours-only
    reason: KEEP_OURS_IN_MANIFEST_2
    does: uppstroms agd fil under forlaggets retired namn; flyttad ur inventariets rader 2026-12-14 (raden var `category: ours-only`, which a renamed upstream file is not)
      F: present :: F->ours 213/20 :: F->tag 0/228 :: T-motsvarighet src/models/qwen4/execution/parameters.cpp :: git parerar den inte som rename (<50%); namnbytet foljer slakten
      SHA-256 av git show R:src/models/qwen4_exp/execution/parameters.cpp = 468a6dbd017e75c0206fd1807f59894993083a8da142d88cae8bba0049d744d4
      posten som ager filen: manifest 2 `## Undantagna fran ankare` (keep-ours med SHA-256-identitet)

    file: src/models/qwen4_exp/execution/parameters.h
    category: ours-only
    reason: KEEP_OURS_IN_MANIFEST_2
    does: uppstroms agd fil under forlaggets retired namn; flyttad ur inventariets rader 2026-12-14 (raden var `category: ours-only`, which a renamed upstream file is not)
      F: present :: F->ours 59/6 :: F->tag 0/109 :: T-motsvarighet src/models/qwen4/execution/parameters.h :: git parerar den inte som rename (<50%); namnbytet foljer slakten
      SHA-256 av git show R:src/models/qwen4_exp/execution/parameters.h = 51e9865258179f4b37b615d3e228668c6ab9d5534baa45783cdfd99aea91c7b4
      posten som ager filen: manifest 2 `## Undantagna fran ankare` (keep-ours med SHA-256-identitet)

    file: src/models/qwen4_exp/load.h
    category: ours-only
    reason: KEEP_OURS_IN_MANIFEST_2
    does: uppstroms agd fil under forlaggets retired namn; flyttad ur inventariets rader 2026-12-14 (raden var `category: ours-only`, which a renamed upstream file is not)
      F: present :: F->ours 9/0 :: F->tag 0/54 :: T-motsvarighet src/models/qwen4/load.h :: git parerar den inte som rename (<50%); namnbytet foljer slakten
      SHA-256 av git show R:src/models/qwen4_exp/load.h = 83e54a01378398ca4430c6c3d35f50ae5b3fef0a7488dfebf70b85d8208bf854
      posten som ager filen: manifest 2 `## Undantagna fran ankare` (keep-ours med SHA-256-identitet)

    file: src/models/qwen4_exp/model.h
    category: ours-only
    reason: KEEP_OURS_IN_MANIFEST_2
    does: uppstroms agd fil under forlaggets retired namn; flyttad ur inventariets rader 2026-12-14 (raden var `category: ours-only`, which a renamed upstream file is not)
      F: present :: F->ours 6/10 :: F->tag 0/90 :: T-motsvarighet src/models/qwen4/model.h :: git parerar den inte som rename (<50%); namnbytet foljer slakten
      SHA-256 av git show R:src/models/qwen4_exp/model.h = aa4a39072b0f5fb1bdb89666facacf893bcac5cd08a6368b6130e1ee4e6f14cc
      posten som ager filen: manifest 2 `## Undantagna fran ankare` (keep-ours med SHA-256-identitet)

    file: src/models/qwen4_exp/program/prefill_walk.cpp
    category: ours-only
    reason: KEEP_OURS_IN_MANIFEST_2
    does: uppstroms agd fil under forlaggets retired namn; flyttad ur inventariets rader 2026-12-14 (raden var `category: ours-only`, which a renamed upstream file is not)
      F: present :: F->ours 290/39 :: F->tag 0/353 :: T-motsvarighet src/models/qwen4/program/prefill_walk.cpp :: git parerar den inte som rename (<50%); namnbytet foljer slakten
      SHA-256 av git show R:src/models/qwen4_exp/program/prefill_walk.cpp = 35484a25e4d67098202524877095f28776aa902dce24e1c717286935d8531a7a
      posten som ager filen: manifest 2 `## Undantagna fran ankare` (keep-ours med SHA-256-identitet)

    file: src/models/qwen4_exp/program/prefix/prefix_cache.cpp
    category: ours-only
    reason: KEEP_OURS_IN_MANIFEST_2
    does: uppstroms agd fil under forlaggets retired namn; flyttad ur inventariets rader 2026-12-14 (raden var `category: ours-only`, which a renamed upstream file is not)
      F: present :: F->ours 108/23 :: F->tag 0/555 :: T-motsvarighet src/models/qwen4/program/prefix/prefix_cache.cpp :: git parerar den inte som rename (<50%); namnbytet foljer slakten
      SHA-256 av git show R:src/models/qwen4_exp/program/prefix/prefix_cache.cpp = f58df2c29cc0045310dd046f39c211e9193757c5c420b117998f1e2f5ef7c218
      posten som ager filen: manifest 2 `## Undantagna fran ankare` (keep-ours med SHA-256-identitet)

    file: tests/models/qwen4_exp/test_expert_fault_real.cpp
    category: ours-only
    reason: KEEP_OURS_IN_MANIFEST_2
    does: uppstroms agd fil under forlaggets retired namn; flyttad ur inventariets rader 2026-12-14 (raden var `category: ours-only`, which a renamed upstream file is not)
      F: present :: F->ours 3/4 :: F->tag 0/130 :: T-motsvarighet tests/models/qwen4/test_expert_fault_real.cpp :: git parerar den inte som rename (<50%); namnbytet foljer slakten
      SHA-256 av git show R:tests/models/qwen4_exp/test_expert_fault_real.cpp = 89a67ae5f5e5d361a514db71aa40d8cf12d650b4fcbbfdbf28c046df7a566826
      posten som ager filen: manifest 2 `## Undantagna fran ankare` (keep-ours med SHA-256-identitet)

    file: tests/models/qwen4_exp/test_host_expert_tier.cpp
    category: ours-only
    reason: KEEP_OURS_IN_MANIFEST_2
    does: uppstroms agd fil under forlaggets retired namn; flyttad ur inventariets rader 2026-12-14 (raden var `category: ours-only`, which a renamed upstream file is not)
      F: present :: F->ours 388/13 :: F->tag 0/378 :: T-motsvarighet tests/models/qwen4/test_host_expert_tier.cpp :: git parerar den inte som rename (<50%); namnbytet foljer slakten
      SHA-256 av git show R:tests/models/qwen4_exp/test_host_expert_tier.cpp = 34fcde2deaf5e85b3d34e11c4fc5bfc4f4bd457bb19b294b8dea1e48d37ba696
      posten som ager filen: manifest 2 `## Undantagna fran ankare` (keep-ours med SHA-256-identitet)

    file: tests/models/qwen4_exp/test_host_tier.cpp
    category: ours-only
    reason: KEEP_OURS_IN_MANIFEST_2
    does: uppstroms agd fil under forlaggets retired namn; flyttad ur inventariets rader 2026-12-14 (raden var `category: ours-only`, which a renamed upstream file is not)
      F: present :: F->ours 43/2 :: F->tag 0/477 :: T-motsvarighet tests/models/qwen4/test_host_tier.cpp :: git parerar den inte som rename (<50%); namnbytet foljer slakten
      SHA-256 av git show R:tests/models/qwen4_exp/test_host_tier.cpp = a8fb33a2ced433b2cf773d76a36d9b12642f6c75afbad52341156ed56f4bc83f
      posten som ager filen: manifest 2 `## Undantagna fran ankare` (keep-ours med SHA-256-identitet)

    file: tests/models/qwen4_exp/test_preemption_real.cpp
    category: ours-only
    reason: KEEP_OURS_IN_MANIFEST_2
    does: uppstroms agd fil under forlaggets retired namn; flyttad ur inventariets rader 2026-12-14 (raden var `category: ours-only`, which a renamed upstream file is not)
      F: present :: F->ours 46/14 :: F->tag 0/164 :: T-motsvarighet tests/models/qwen4/test_preemption_real.cpp :: git parerar den inte som rename (<50%); namnbytet foljer slakten
      SHA-256 av git show R:tests/models/qwen4_exp/test_preemption_real.cpp = 0ad140e9fb85b4fc2348a861e539b6b5f9eea474a722ffde3ac426f2d4e4d6f7
      posten som ager filen: manifest 2 `## Undantagna fran ankare` (keep-ours med SHA-256-identitet)

    file: tests/models/qwen4_exp/test_prefix_cache_real.cpp
    category: ours-only
    reason: KEEP_OURS_IN_MANIFEST_2
    does: uppstroms agd fil under forlaggets retired namn; flyttad ur inventariets rader 2026-12-14 (raden var `category: ours-only`, which a renamed upstream file is not)
      F: present :: F->ours 147/33 :: F->tag 0/350 :: T-motsvarighet tests/models/qwen4/test_prefix_cache_real.cpp :: git parerar den inte som rename (<50%); namnbytet foljer slakten
      SHA-256 av git show R:tests/models/qwen4_exp/test_prefix_cache_real.cpp = 5f33689e95fcc06422a8a507e8dba5695cf929fbb89dff2e98feefea8e0b3dad
      posten som ager filen: manifest 2 `## Undantagna fran ankare` (keep-ours med SHA-256-identitet)

    file: src/models/qwen4_exp/program/prefix/persist.cpp
    category: ours-only
    reason: DUPLICATE_OF
    does: uppstroms agd fil under forlaggets retired namn; flyttad ur inventariets rader 2026-12-14 (raden var `category: ours-only`, which a renamed upstream file is not)
      F: present :: F->ours -/- :: F->tag 0/415 :: T-motsvarighet src/models/qwen4/program/prefix/persist.cpp :: git parerar den inte som rename (<50%); namnbytet foljer slakten
      SHA-256 av git show R:src/models/qwen4_exp/program/prefix/persist.cpp = fe4c13489187872cb297409aea84cff305618df4155a457ec5995f9331cb94ec
      posten som ager filen: manifest 2 `## Uteslutna filer (basversionen tas)` (basversionen tas, ingen keep-ours)
      kodval DUPLICATE_OF, matt 2026-12-14: filen pa var sokvag ar en kopia av en fil uppstroms ager under sitt eget namn, inte en implementering vi sprungit ifran - den rordes aldrig efter forkpunkten (git diff --numstat F R -- den sokvagen ger tom utskrift, alltsa 0/0; F->tag 0/415), och basens version tas av manifest 2
      dubbletten ar namn- och aganderattsvis, inte bytevis: var fil i R har 415 rader och SHA-256 fe4c13489187872cb297409aea84cff305618df4155a457ec5995f9331cb94ec, taggens src/models/qwen4/program/prefix/persist.cpp har 102 rader och SHA-256 bb67d2914e89f94a291f1244ee3102169e0113dde932e48fe0ca460917bb2522 (bada matta av git show), sa SUPERSEDED_BY_CURRENT_IMPLEMENTATION vore en paastand om en egen implementation som grenen aldrig har haft


## Undantagna fran ankare

Tillagda filer som ingen filunik token kan nata: hela innehallet ar prose, data
eller maskinspecifika kommandorader, och ett generiskt ord (tier C) skulle lata
grinden godkanna en fil vars innehall bytts ut. De ar inte fria fran kontroll: varje fil
ar pins med SHA-256 pa sin blob i R och maste finnas i copy-set, vilket ar det
enda som flyttar den. Grinden kontrollerar existens i R, franvaro i T, SHA-256
match och copy-set-medlemskap per post.

Varje post bar `category: ours-only` - en ANKARTOM-post klassificerar en tillagd fil.
Samma sektionsnamn anvands av manifest 2 for dess 41 keep-ours-filer, och dar ar det
tillatna vardet bucketvardet `fork-leg`/`fork-owns`; reason-koderna
`BOTH_SIDES_MODIFIED` och `HISTORY_UNRESOLVED` ar vad grinden skiljer at. Ett avvikande
varde, eller en saknad nyckel, ar ett strukturellt fel (exit 2).

Antal poster: 2.

    file: docs/maintainer/image-integration-points.md
    category: ours-only
    reason: ANKARTOM
    sha256: ede3a2820e62ef1ebe930deebc663322d45bcd5519cc9af0f8db31855ac038f5
    copy-set: ja
    does: dokument utan filunik identifierare; 2465 rader, 214502 bytes (matt hos oss: git show 3159d5ca8:docs/maintainer/image-integration-points.md, SHA-256 foretagsraden ovan; ommt 2026-12-29 efter clamp-legen, vars seam-ommatning flyttade filen fran 2458 rader och 213800 bytes)
      R: present, T: absent, F: absent; SHA-256 matt av git show R:docs/maintainer/image-integration-points.md
      bast available token: image-integration-points(tier NONE, R-spridning 12)

    file: docs/maintainer/qwen-image-2-1-variables.md
    category: ours-only
    reason: ANKARTOM
    sha256: 5892774c82841df998aa4b2257eb8e07a968bd54fc97858a4275e0ba657519bd
    copy-set: ja
    does: dokument utan filunik identifierare; 326 rader, 50369 bytes (matt hos oss: git show 3945b5437:docs/maintainer/qwen-image-2-1-variables.md, SHA-256 foretagsraden ovan)
      R: present, T: absent, F: absent; SHA-256 matt av git show R:docs/maintainer/qwen-image-2-1-variables.md
      bast available token: qwen-image-2-1-variables(tier NONE, R-spridning 16)

## Ankare-undantag fran manifest 2 (de 41)

Manifest 2:s sektion `## Manifest 3` namner 41 filer som inte ar ankarkontrollbara.
De ar **inte** en del av inventariet har: matt ar 41/41 narvarande i T, 0/41 i den
tillagda listan och 0/41 i copy-set. De ar uppstroms agda filer dar manifest 2
inte kunde bygga en rad-behovande ankar, sa de ags av manifest 2 och star inte i
`## Undantagna fran ankare` - den listan kan en fil som finns i T aldrig uppfylla,
eftersom grinden kravar franvaro i T och copy-set-medlemskap. De listes har med
SHA-256 av `git show R:<path>` for att deras odde ska vara followingsbar.

Prosa, inte 4-rummarsnycklar: listan ar dokumentation fran manifest 2 och ska inte
tolkas som en inventariesektion av grinden. Den har grinden bara kontrollerar de
tre sektioner manifest 3 ar ett avtal for (`## Undantagna filer`,
`## Undantagna fran ankare`, `## Featurekontrakt`); en fil som finns i T kan
uppfylla den listan aldrig, sa de 41 hadde failat grinden pa ett krav de inte kan
upa. Formatet ar husstil fran manifest 2 (`sokvag :: kod :: bevis`).

- bench/CMakeLists.txt :: MANIFEST2_ANKARTOM :: R: present, T: present, F: present; SHA-256 0937b00c1cededc10f0c8a633a6610fb582f42a7c51905e7e98cdf34de25d761 (matt av git show R:bench/CMakeLists.txt); copy-set: nej (copy-set ar filer som inte finns uppstroms)
- bench/ops/roofline.h :: MANIFEST2_ANKARTOM :: R: present, T: present, F: absent; SHA-256 2a16b31002d15f9d4fb278c6512165d229ee7a2cbdb58c80c8fd032e3645a7bc (matt av git show R:bench/ops/roofline.h); copy-set: nej (copy-set ar filer som inte finns uppstroms)
- eval/corpora/decode-4m/README.md :: MANIFEST2_ANKARTOM :: R: present, T: present, F: absent; SHA-256 9c5edd920707862d90d937d482c54f02609f33782a19e882214d146948f30d39 (matt av git show R:eval/corpora/decode-4m/README.md); copy-set: nej (copy-set ar filer som inte finns uppstroms)
- eval/corpora/decode-4m/manifest.json :: MANIFEST2_ANKARTOM :: R: present, T: present, F: absent; SHA-256 3619646ebf261d9338994dc3996edfd3c6fcf5bcc297d5ee38a1aa1403607e3e (matt av git show R:eval/corpora/decode-4m/manifest.json); copy-set: nej (copy-set ar filer som inte finns uppstroms)
- eval/corpora/decode-4m/provenance/wikitext.jsonl :: MANIFEST2_ANKARTOM :: R: present, T: present, F: absent; SHA-256 7d7bb39f72c9752f41d78bdb9714a8852e37cd2b29bb63244a74f7ee598f8f05 (matt av git show R:eval/corpora/decode-4m/provenance/wikitext.jsonl); copy-set: nej (copy-set ar filer som inte finns uppstroms)
- eval/corpora/iqs-1/data/chinese/zh-0.txt :: MANIFEST2_ANKARTOM :: R: present, T: present, F: absent; SHA-256 51b03f080a4b372ab709fad9c020c8ed1c52d264f2774b89d5b0ed5998561717 (matt av git show R:eval/corpora/iqs-1/data/chinese/zh-0.txt); copy-set: nej (copy-set ar filer som inte finns uppstroms)
- eval/corpora/iqs-1/data/chinese/zh-1.txt :: MANIFEST2_ANKARTOM :: R: present, T: present, F: absent; SHA-256 cd13bc6b0e08b664c9dbfb666d8f6f29d2ac3a2d8106588f52fbe87ae4993423 (matt av git show R:eval/corpora/iqs-1/data/chinese/zh-1.txt); copy-set: nej (copy-set ar filer som inte finns uppstroms)
- eval/corpora/iqs-1/data/chinese/zh-2.txt :: MANIFEST2_ANKARTOM :: R: present, T: present, F: absent; SHA-256 ddcd7a4211dfd74182d1994912f02767b8b19bbad870e5b9a095b3f27b3f0a2c (matt av git show R:eval/corpora/iqs-1/data/chinese/zh-2.txt); copy-set: nej (copy-set ar filer som inte finns uppstroms)
- eval/corpora/iqs-1/data/chinese/zh-6.txt :: MANIFEST2_ANKARTOM :: R: present, T: present, F: absent; SHA-256 874b479ad32f60381606159bb9754db129f158605f2349a7015b6e0c2b2cc7d5 (matt av git show R:eval/corpora/iqs-1/data/chinese/zh-6.txt); copy-set: nej (copy-set ar filer som inte finns uppstroms)
- eval/corpora/iqs-1/data/chinese/zh-7.txt :: MANIFEST2_ANKARTOM :: R: present, T: present, F: absent; SHA-256 0e6f13f9b252e03d3ee674a13a711550282c20528ba19d440bad30d66fa5428d (matt av git show R:eval/corpora/iqs-1/data/chinese/zh-7.txt); copy-set: nej (copy-set ar filer som inte finns uppstroms)
- eval/corpora/iqs-1/data/english_long_form/en-long-1.txt :: MANIFEST2_ANKARTOM :: R: present, T: present, F: absent; SHA-256 a8c2c62974f75df19abbcac2478a669531752374198b7513014b54a9b90ede6b (matt av git show R:eval/corpora/iqs-1/data/english_long_form/en-long-1.txt); copy-set: nej (copy-set ar filer som inte finns uppstroms)
- eval/corpora/iqs-1/data/english_long_form/en-long-5.txt :: MANIFEST2_ANKARTOM :: R: present, T: present, F: absent; SHA-256 8c171949d9954298348aa61911fa13cd7550f7fc7119a2b08e0626e2b4e3de53 (matt av git show R:eval/corpora/iqs-1/data/english_long_form/en-long-5.txt); copy-set: nej (copy-set ar filer som inte finns uppstroms)
- eval/corpora/iqs-1/data/english_reference/en-ref-6.txt :: MANIFEST2_ANKARTOM :: R: present, T: present, F: absent; SHA-256 ea44a04a948f893f18b1446666f0cb5dcf88c36280274814af8cea47dcd2e615 (matt av git show R:eval/corpora/iqs-1/data/english_reference/en-ref-6.txt); copy-set: nej (copy-set ar filer som inte finns uppstroms)
- eval/corpora/iqs-1/data/german/de-0.txt :: MANIFEST2_ANKARTOM :: R: present, T: present, F: absent; SHA-256 a64b321ea8987413246690cc46d25fbc5d95019345d6662f75705b8d81620f2e (matt av git show R:eval/corpora/iqs-1/data/german/de-0.txt); copy-set: nej (copy-set ar filer som inte finns uppstroms)
- eval/corpora/iqs-1/data/german/de-1.txt :: MANIFEST2_ANKARTOM :: R: present, T: present, F: absent; SHA-256 72696a4f536e80307ee2b1a23f165333649ba6e2989964653e7323b367eca99e (matt av git show R:eval/corpora/iqs-1/data/german/de-1.txt); copy-set: nej (copy-set ar filer som inte finns uppstroms)
- eval/corpora/iqs-1/data/german/de-2.txt :: MANIFEST2_ANKARTOM :: R: present, T: present, F: absent; SHA-256 d77449aaad5f0ff509b9874df45c1c2ebd3fe6e1987b7ff500ba447b1f427177 (matt av git show R:eval/corpora/iqs-1/data/german/de-2.txt); copy-set: nej (copy-set ar filer som inte finns uppstroms)
- eval/corpora/iqs-1/data/german/de-3.txt :: MANIFEST2_ANKARTOM :: R: present, T: present, F: absent; SHA-256 595ef3649947dc616025ee37d108c26f1f81b3464ea549ec0a94d884c7b608e0 (matt av git show R:eval/corpora/iqs-1/data/german/de-3.txt); copy-set: nej (copy-set ar filer som inte finns uppstroms)
- eval/corpora/iqs-1/data/german/de-4.txt :: MANIFEST2_ANKARTOM :: R: present, T: present, F: absent; SHA-256 821b76f1156eabfd5616f2cc6e5c5c92211e8eecec64c6026c1963ca7db8116a (matt av git show R:eval/corpora/iqs-1/data/german/de-4.txt); copy-set: nej (copy-set ar filer som inte finns uppstroms)
- eval/corpora/iqs-1/data/german/de-5.txt :: MANIFEST2_ANKARTOM :: R: present, T: present, F: absent; SHA-256 c91cfff296a5835d1a635b217d932e44cd92eb37a26d4aa790f9352a6a75cbb1 (matt av git show R:eval/corpora/iqs-1/data/german/de-5.txt); copy-set: nej (copy-set ar filer som inte finns uppstroms)
- eval/corpora/iqs-1/data/german/de-7.txt :: MANIFEST2_ANKARTOM :: R: present, T: present, F: absent; SHA-256 a40fc44bfc31e021570f32079b190dd6d129cc2d0a57aae8d690677fe9889756 (matt av git show R:eval/corpora/iqs-1/data/german/de-7.txt); copy-set: nej (copy-set ar filer som inte finns uppstroms)
- eval/corpora/iqs-1/data/mathematics/math-1.txt :: MANIFEST2_ANKARTOM :: R: present, T: present, F: absent; SHA-256 859c6705176df7c90ceb605d6c5d1cab506adc175e745c5724cbb48229d4d3f4 (matt av git show R:eval/corpora/iqs-1/data/mathematics/math-1.txt); copy-set: nej (copy-set ar filer som inte finns uppstroms)
- eval/corpora/iqs-1/data/mathematics/math-4.txt :: MANIFEST2_ANKARTOM :: R: present, T: present, F: absent; SHA-256 61c0a300bc79df7f9991320d25b62e61967b0d15040776a6f05e18f8d1b9a159 (matt av git show R:eval/corpora/iqs-1/data/mathematics/math-4.txt); copy-set: nej (copy-set ar filer som inte finns uppstroms)
- eval/corpora/iqs-1/data/mathematics/math-5.txt :: MANIFEST2_ANKARTOM :: R: present, T: present, F: absent; SHA-256 4792d0521716b004a55ed3135db17ab634ac0e7d56ac68ac08426489f1a95f0d (matt av git show R:eval/corpora/iqs-1/data/mathematics/math-5.txt); copy-set: nej (copy-set ar filer som inte finns uppstroms)
- eval/corpora/iqs-1/tasks/gsm8k-250.jsonl :: MANIFEST2_ANKARTOM :: R: present, T: present, F: absent; SHA-256 186b9b04478c5293a650945c9b6ef2af5ec506eda44807b02dedfa9e4db9877f (matt av git show R:eval/corpora/iqs-1/tasks/gsm8k-250.jsonl); copy-set: nej (copy-set ar filer som inte finns uppstroms)
- model-cards/Ornith-1.5-122B-NVFP4-Infernix/config.json :: MANIFEST2_ANKARTOM :: R: present, T: present, F: absent; SHA-256 6936b666997a98bb9ac90d28b885a999a585e071db2b6f3a611ee6ed947b8dbb (matt av git show R:model-cards/Ornith-1.5-122B-NVFP4-Infernix/config.json); copy-set: nej (copy-set ar filer som inte finns uppstroms)
- model-cards/Qwen3.8-Flash-Next-DFlash2-Infernix/NOTICE :: MANIFEST2_ANKARTOM :: R: present, T: present, F: absent; SHA-256 7bdd8e1c04531faedd0ad51506b25f4b6c9b4aca201034d5d159c99e1de0615c (matt av git show R:model-cards/Qwen3.8-Flash-Next-DFlash2-Infernix/NOTICE); copy-set: nej (copy-set ar filer som inte finns uppstroms)
- model-cards/Qwen3.8-Flash-Next-DFlash2-Infernix/config.json :: MANIFEST2_ANKARTOM :: R: present, T: present, F: absent; SHA-256 0224d1b1a0f92c5670b1b024a4531d268c527e3e7c1126ae5141e0bc7e97088d (matt av git show R:model-cards/Qwen3.8-Flash-Next-DFlash2-Infernix/config.json); copy-set: nej (copy-set ar filer som inte finns uppstroms)
- model-cards/Qwen3.8-Flash-Next-FP8-Infernix/NOTICE :: MANIFEST2_ANKARTOM :: R: present, T: present, F: absent; SHA-256 a2e8ecf40c1b4f1262cb0fdcae4c8177ae2e63f411671af2489843096356c4fb (matt av git show R:model-cards/Qwen3.8-Flash-Next-FP8-Infernix/NOTICE); copy-set: nej (copy-set ar filer som inte finns uppstroms)
- model-cards/Qwen3.8-Flash-Next-FP8-Infernix/config.json :: MANIFEST2_ANKARTOM :: R: present, T: present, F: absent; SHA-256 6d98fcb1761a00bd54834c5930ee9edf5af5444094ad9fede8f4143bd100b0e8 (matt av git show R:model-cards/Qwen3.8-Flash-Next-FP8-Infernix/config.json); copy-set: nej (copy-set ar filer som inte finns uppstroms)
- pytest.ini :: MANIFEST2_ANKARTOM :: R: present, T: present, F: absent; SHA-256 4295ad423f838d911f16c06b5b915e2f142efa47199d75b795d7d229528a8a97 (matt av git show R:pytest.ini); copy-set: nej (copy-set ar filer som inte finns uppstroms)
- src/core/link_probe.h :: MANIFEST2_ANKARTOM :: R: present, T: present, F: present; SHA-256 f4aa1500edae9263418dfee68d139064c4dacd0b6daafeca3251ef1de6847906 (matt av git show R:src/core/link_probe.h); copy-set: nej (copy-set ar filer som inte finns uppstroms)
- src/ops/common/dflash_rope_table.h :: MANIFEST2_ANKARTOM :: R: present, T: present, F: absent; SHA-256 341782e4c7a559f1d144aee97621ccb8fefbeae3c0b8a611bebd487eec4b590c (matt av git show R:src/ops/common/dflash_rope_table.h); copy-set: nej (copy-set ar filer som inte finns uppstroms)
- src/ops/launcher/gdn_gating.h :: MANIFEST2_ANKARTOM :: R: present, T: present, F: present; SHA-256 7174a07237327c6808d5065fe6e7f8ea9f9d30728868a28b549eb7d878cffe1f (matt av git show R:src/ops/launcher/gdn_gating.h); copy-set: nej (copy-set ar filer som inte finns uppstroms)
- src/ops/launcher/token_constraint.h :: MANIFEST2_ANKARTOM :: R: present, T: present, F: present; SHA-256 b39ed5bb91d4ab32596b01eb2da30b41398d2a1fc230fc12305846706ae61988 (matt av git show R:src/ops/launcher/token_constraint.h); copy-set: nej (copy-set ar filer som inte finns uppstroms)
- src/ops/linear/q4/shapes/n131072_k3072.cu :: MANIFEST2_ANKARTOM :: R: present, T: present, F: absent; SHA-256 3bd9d18d0774399f0540ea8cf53e8a493d0643c3cfc6ca927ea6d850dd9fc72f (matt av git show R:src/ops/linear/q4/shapes/n131072_k3072.cu); copy-set: nej (copy-set ar filer som inte finns uppstroms)
- tests/fixtures/expert_cache/lfru_conformance.txt :: MANIFEST2_ANKARTOM :: R: present, T: present, F: present; SHA-256 d65ce968a90c814382736615164765ef7ac691d0419be4c324c04730a783e345 (matt av git show R:tests/fixtures/expert_cache/lfru_conformance.txt); copy-set: nej (copy-set ar filer som inte finns uppstroms)
- tests/ops/dirty_shared_memory.h :: MANIFEST2_ANKARTOM :: R: present, T: present, F: absent; SHA-256 01457e16491f7d7068536fbc972b0a9b007570e15e92066fbe83ea9723faae21 (matt av git show R:tests/ops/dirty_shared_memory.h); copy-set: nej (copy-set ar filer som inte finns uppstroms)
- tools/artifact/codecs/__init__.py :: MANIFEST2_ANKARTOM :: R: present, T: present, F: present; SHA-256 fa499b142f8588842f8f16d752bab384f0c0ab9a7871d20bc677ff03e05f43d8 (matt av git show R:tools/artifact/codecs/__init__.py); copy-set: nej (copy-set ar filer som inte finns uppstroms)
- tools/artifact/codecs/ggml_tables.py :: MANIFEST2_ANKARTOM :: R: present, T: present, F: absent; SHA-256 15522303f04fbdca505c0ae1aeccde1c2e237ffd5c333a5015f572a48546afa0 (matt av git show R:tools/artifact/codecs/ggml_tables.py); copy-set: nej (copy-set ar filer som inte finns uppstroms)
- tools/quality/__init__.py :: MANIFEST2_ANKARTOM :: R: present, T: present, F: absent; SHA-256 e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855 (matt av git show R:tools/quality/__init__.py); copy-set: nej (copy-set ar filer som inte finns uppstroms)
- tools/quality/shadow/__init__.py :: MANIFEST2_ANKARTOM :: R: present, T: present, F: absent; SHA-256 e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855 (matt av git show R:tools/quality/shadow/__init__.py); copy-set: nej (copy-set ar filer som inte finns uppstroms)

## Featurekontrakt

Kontrakten ar harnledda fran R symbol per symbol (git grep pa R), **aldrig**
genererade ur manifest 3:s egna rader. Ett kontrakt som skrivs fran raderna det
skulle granska bevisar ingenting: det ar den cirkelbevis-varningen grinden skyddar
mot. `required anchors:` ar en lista `sokvag::token1,token2; sokvag::token` -
deklaration, definition, integration. Grinden mater varje token pathavgransat i R.

`does:`-talen ar dokumentation, inte forvantat varde. Grinden mater sjalv varje par i
R med `git grep -c --fixed-strings` och haller mal-tradet mot den matta siffran, sa
forvantaningen kommer fran referensen och inte fran den sidan den ska granska. Ett
`does:`-tal som inte stammer med R ar en namngiven defekt i manifesten
(`CONTRACT_PIN_R`), inte ett tyst godkannande, och ett par som inte har nagra tal i
`does:` ar fortfarande matt mot R (det raknas som UNPINNED, sa dokumentationsgapet
syns i stallet for att gora kontrollen villkorlig).

Ett par har ETT tal. Samma fil och token kan namnas av flera roller (deklaration,
definition, integration), men da maste alla fragmenten for paret bara samma siffra, och
den siffran ar den R mater. Grinden jamforer de dokumenterade talen med referensens tal,
inte som medlemskap i mangden av dem: ett korrekt tal vid sidan av ett felaktigt kan inte
sona det felaktiga.

Mal-sidan raknar KODRADER. Grinden tar bort C++-kommentarer (en `//`-svans, ett
`/* */`-spann och varje rad inuti ett sadant block) pa bade referens- och mal-sidan innan
den jamforar, sa en token som bara forekommer i en kommentar inte raknas. Ett par som R
bara namner i kommentarrader ar en namngiven defekt (`CONTRACT_ANCHOR_COMMENT_ONLY`) och
ar inte matt mot mal-tradet alls: det lamnar inget kodbevis for porten, bara dokumentation
av att nagon har skrivit ordet. Sadana par ar markerade i texten nedan, och de ar verkliga
fynd, inte brus: token som ska bevisa en bildleg maste namnas av en kodrad.

Antalen ar en del av avtalet: grinden kraver minst tva kontraktrader och bada
featurenamnen `clamp` och `image` (exit 2), sa listan kan inte krympas till en post for
att ga i gront. Samma regel kraver att `## Familj:`-sektionerna finns kvar (se
`## Radformatet`).

Kontraktet kan inte tystnas av en dokumentredigering. Round 2:s mattrande visade att
det gick: en rad med tom `required anchors:` gav `pairs=0 ok=0 failed=0` utan namnad
defekt och manifest 3 tryckte `VERDICT: OK`, och att bara ta bort de da atta roda paren
gav `pairs=16 ok=16 failed=0`, `VERDICT: OK`, med oforandrad exitkod for korningen.
Grinden kraver darfor, som strukturella fel (exit 2, inte exit 1 - ett manifest som kan
tystnas ar inte anvandbart, och 2 skiljer "avtalet ar trasigt" fran "porten ar fardig"):

  (a) `required anchors:` ar inte tom: raden maste expandera till minst ett par
      `sokvag::token`, eftersom bada ankar-kontrollerna itererar exakt den listan;
  (b) varje `does:`-fragments par `(sokvag, token)` ar ett ankarpar, och varje fil i
      `required_files:` forekommer som en ankarvag - text utanfor ankarlistan las av
      ingen kontroll och far inte longer utge sig for att vara ett bevis. Formen som
      kravs ar roll + token + sokvag (`deklaration|definition|integration for <token>:
      <sokvag>`), MED ELLER UTAN mattledden `(N forekomster matta i ...)`: ett fragment
      som hoppar over siffran ar fortfarande en par-plan utanfor ankarlistan, och det
      var precis sa en odebad text tog sig in (round 3: ett stycke `integration for
      GhostToken: src/serve/serve_options.cpp (mattas i git show R)` korde exit 1 med 0
      defekter, medan samma stycke med tal korde exit 2);
  (c) ett GOLV per kontrakt, matt pa de DISTINKTA paren: `clamp` minst 10, `image`
      minst 24, matta fran den levererade filen den 2026-12-14 (clamp-raden star i 10
      distinkta par, 12 `does:`-fragment, 10 pins, 4 `required_files:`; bild-raden i 24
      distinkta par, 20 fragment, 18 pins, 13 filer) och skrivna i grinden som
      `CONTRACT_MIN_ANCHOR_PAIRS`, sa talet inte kan sankas fran den sida det ska
      granska. Ett par till ar tillatet, ett par bort ar en namngiven defekt som
      raknar upp de kvarvarande paren. Golvet raknar DISTINKTA par, inte listposter, och
      en DUBBLETT i `required anchors:` ar darfor en egen namngiven defekt: listan ar en
      mangd par, en kopia av ett par som redan finns mater samma sak en gang till och
      fyller golvet utan att ta med nagot ankare (round 3: att ta bort
      `src/serve/serve_options.h::thinking_budget_policy`, dess fragment och lagga till
      en kopia av `include/infernix/types.h::ThinkingBudgetPolicy` gav exit 1, 0
      defekter, oforandrade raknare och en logg som skilde sig fran baslinjen bara pa
      `manifest :`-raden);
  (d) ett gront par far inte vila pa den sankta R-forvantningen: kodtalen jamfors mot
      referensens kodantal, och som skydd jamfors paret aven med alla rader (git grep -c
      utan strippning). Kodtalen stammer men totaltalen gor det inte, ar paret en
      namngiven rad (`CONTRACT_ANCHOR_LOWERED`, aggregate `contract-target-lowered`) -
      textstripparen (en `//` i en strang-literal, ett `/*` i ett `R"(...)"`) kan sanka
      forvantningen tills den moter ett mal-trad som tappat just den kodraden.

  (e) MEDLEMSKAP mot grindens egen lista, matt i inventariepasset
      (`contract_membership_defects`, exit 2): varje par grinden registrerade for kontraktet
      (`CONTRACT_RECORDED_ANCHOR_PAIRS`, de 34 levererade paren, matta fran denna fil den
      2026-12-15 med grindens egen `contract_anchor_pairs`) finns kvar i `required anchors:`.
      Ett par till ar tillatet, ett par som forsvinner ar en namngiven defekt som namner det
      bortagna parets sokvag och token. Golvet alest klarar inte detta, for golvet raknar
      listans STORLEK och inte dess INNEHALL: round 4 mats med tre byten av precis den typen,
      bland dem ett da token i posten
      `src/serve/image_generation_service.cpp::prompt_enhancer,ImageJob` byttes mot
      bas64-alfabetets strang-literal, som samma fil verkigen bar i R:s kod (raw=1, code=1) -
      korningen blev exit 1 med levererade raknare, 8 namngigna roda rader, domrader
      8/1018/0+13 och en logg som skilde sig fran baslinjen bara pa `manifest :`-raden; samma
      klass tog bort `src/serve/serve_options.h::thinking_budget_policy` och bytte ut
      korningens enda verkliga koddefekt `apps/serve/main.cpp::image_startup` mot
      `engine_diagnostic_observer`. Listan ligger i grinden for att en kanonisk lista i
      manifestet vore sjalvrefererande: samma redigering tar bort ankaret och dess varden
      bredvid. Round 4 avvisade darfor en kanonisk lista, och granskarens round 4 punk 2
      kallade den grunden en falsk dikotomi - den delen har ratt for sig, en SUBSET-test i
      grinden varken ar sjalvrefererande eller forbjuder tillvaxt;
  (f) ANKAREN FINNS I REFERENSENS KOD, matt i samma pass (exit 2): varje par i `required
      anchors:` forekommer i den R-blob som parets egen sokvag pekar pa, i minst en rad och i
      minst en ICKE-KOMMENTARRAD (allt: `git grep -c --fixed-strings <token> <ours> -- <path>`,
      kod: samma blob kommentarstrippad med grindens egen strippare). Ett par vars token filen
      inte bar alls ar ett fabrikaterat ankare - vanligaste formen ar en symbol fran en ANNAN
      fils R-blob klistrad pa denna sokvag, och ett ord som aldrig ar en symbol gar samma vag -
      och ett par som referensen bara namner i kommentarrader kan inte certifiera nagon portad
      leg. De sju levererade paren som R bara bar i kommentarer ar undantagna genom (e): deras
      status ar grindens egen matning, var run skriver dem som namngiven rad
      (`CONTRACT_ANCHOR_COMMENT_ONLY`, aggregerat `contract-target-comment-only pairs=7`), och
      ingen regel kan krava kod dar referensen inte har nagon. Ett NYTT par som bara finns i
      kommentarer ar en defekt: flytta ankaret till en fil och symbol som R bar som kod.

Det som ar kvar, och som ingen matning nar: ett par som verkigen finns i den fils R-kod det
namner men som inte har nagon roll i benet (granskarens `engine_diagnostic_observer` ar ett
sadant). Det ar kontraktets SEMANTIK, en egenskap alla manifestgrindar i planen delar, och
sista skyddet ar en manniska som laser `required anchors:` - de matningar som gor den lasningen
billig ar pinsen (matta mot R), de namngigna roda raderna, golvet pa distinkta par och (e)+(f).

Censussen skrivs ut med `--contract-census` (par, distinkta par, dubbletter, golv,
fragment, dokumenterade par, pins, filer, antalen utanfor ankare, comment-only och
lowered per kontrakt, samt en aggregerad rad). Den ar en DISPLAY, inte en grind: den
trycker tal, den nekar inte korningen att ga igenom. Reglerna som nekar finns i
`validate_inventory_row`, som kor i den sanktionerade invokationen utan nagon flagga
alls - (a)-(d) ovan ar exit 2 dar, langre ner an censussen nagon gang, och (e)+(f) ar exit 2 i
inventariepasset, som ocksa kor i den sanktionerade invokationen utan flagga. Censussen visar
for (e)+(f) talen `recorded`, `vanished`, `fabricated-R` och `comment-only-R` per kontrakt,
aldrig som ett beslut. Censussen ar valbar
for att en ren korning av grinden ar byte-reproducerbar och citerad med sha256 i plan,
rapporter och granskningar: en rad till i det utskriftslaget skulle gora alla dessa citat
stalda.

    feature: clamp
    required_files: include/infernix/types/choices.h, include/infernix/types/options.h, src/serve/serve_options.h, src/serve/serve_options.cpp, src/runtime/engine/engine_core.h, src/serve/metrics_json.cpp, src/serve/generation_service.cpp, src/runtime/engine/model_instance.cpp, src/runtime/engine/qwen4_instance.cpp
    required anchors: include/infernix/types/choices.h::ThinkingBudgetPolicy; include/infernix/types/options.h::ThinkingBudgetPolicy,thinking_budget_policy,thinking_budget_message; src/serve/serve_options.h::thinking_budget_message; src/serve/serve_options.cpp::thinking_budget_message; src/runtime/engine/engine_core.h::ThinkingBudgetPolicy,thinking_budget_policy; src/serve/metrics_json.cpp::thinking_budget_message; src/serve/generation_service.cpp::thinking_budget_message; src/runtime/engine/model_instance.cpp::thinking_budget_message; src/runtime/engine/qwen4_instance.cpp::thinking_budget_message
    required target: infernix_serve
    does: kontrakt harnlett fran R, ej fran manifest 3:s rader
      tanking-budget-policy clamp: CLI-flaggan, tolkningen, genomforingen i generation
      deklaration for ThinkingBudgetPolicy: include/infernix/types/choices.h (1 forekomster matta i git show R:include/infernix/types/choices.h)
      deklaration for ThinkingBudgetPolicy: include/infernix/types/options.h (1 forekomster matta i git show R:include/infernix/types/options.h)
      deklaration for thinking_budget_policy: include/infernix/types/options.h (1 forekomster matta i git show R:include/infernix/types/options.h)
      deklaration for thinking_budget_message: include/infernix/types/options.h (1 forekomster matta i git show R:include/infernix/types/options.h)
      deklaration for thinking_budget_message: src/serve/serve_options.h (1 forekomster matta i git show R:src/serve/serve_options.h)
      definition for thinking_budget_message: src/serve/serve_options.cpp (2 forekomster matta i git show R:src/serve/serve_options.cpp)
      integration for ThinkingBudgetPolicy: src/runtime/engine/engine_core.h (3 forekomster matta i git show R:src/runtime/engine/engine_core.h)
      definition for thinking_budget_policy: src/runtime/engine/engine_core.h (4 forekomster matta i git show R:src/runtime/engine/engine_core.h)
      integration for thinking_budget_message: src/serve/metrics_json.cpp (1 forekomster matta i git show R:src/serve/metrics_json.cpp)
      integration for thinking_budget_message: src/serve/generation_service.cpp (1 forekomster matta i git show R:src/serve/generation_service.cpp)
      integration for thinking_budget_message: src/runtime/engine/model_instance.cpp (1 forekomster matta i git show R:src/runtime/engine/model_instance.cpp)
      integration for thinking_budget_message: src/runtime/engine/qwen4_instance.cpp (1 forekomster matta i git show R:src/runtime/engine/qwen4_instance.cpp)
      flytt 2026-12-29, bas windows-2026.12.29 (41feea0418d6), agarens beslut "fa talet i grinden andrat": uppstroms delade include/infernix/types.h i include/infernix/types/{choices,options,...}.h, sa de fem paren pa include/infernix/types.h och de tva policy-paren pa src/serve/serve_options.h och src/serve/serve_options.cpp mater 0 rader i alla blobbar pa levererat huvud och kan inte uppfylla regel (2). De fem paren ar darfor borttagna ur grindens CONTRACT_RECORDED_ANCHOR_PAIRS, och listan ovan ar samma granskning pa den nya layouten: deklarationsbenet i types/choices.h och types/options.h, serve-benet pa det faltet splittringen lamnade i serve_options.h/.cpp (thinking_budget_message), engine-benet oforandrat, och de fyra konsumenterna av faltaget (metrics_json.cpp, generation_service.cpp, model_instance.cpp, qwen4_instance.cpp) ar tillagda for att sattet ska halla sig over golvet 10. Antalen ar matta par for par pa ce01392de av .agent/upstream-check/t68_anchor_measure.py
      target infernix_serve: genererad metadata infernix_serve.vcxproj namner src/serve/serve_options.cpp

    feature: image
    required_files: include/infernix/image/job_helpers.h, src/serve/image_job_store.cpp, include/infernix/image/job_types.h, src/models/qwen_image/image_device_need.h, src/serve/image_chat_hook.cpp, src/serve/openai_images_http.cpp, include/infernix/image/family.h, apps/serve/main.cpp, src/serve/image_startup.h, src/serve/image_startup.cpp, src/serve/http_server.h, src/serve/reference_image.h, plugins/image/serve/image_module.cpp, src/serve/image_generation_service.cpp, plugins/image/families/qwen_image_2_1.cpp
    required anchors: include/infernix/image/job_helpers.h::ImageJob,reference_image; src/serve/image_job_store.cpp::ImageJob; include/infernix/image/job_types.h::image_pipeline; src/models/qwen_image/image_device_need.h::image_pipeline,reference_image; src/serve/image_chat_hook.cpp::image_pipeline,ImageJob; src/serve/openai_images_http.cpp::openai_images,ImageJob; include/infernix/image/family.h::image_startup,qwen_image_2_1,prompt_enhancer; apps/serve/main.cpp::image_startup; src/serve/image_startup.h::start_image_lane; src/serve/image_startup.cpp::start_image_lane,ImageLane; src/serve/http_server.h::image_startup,openai_images; src/serve/reference_image.h::reference_image,openai_images; plugins/image/serve/image_module.cpp::prompt_enhancer,openai_images; src/serve/image_generation_service.cpp::prompt_enhancer,ImageJob; plugins/image/families/qwen_image_2_1.cpp::qwen_image_2_1,ImageJob
    required target: infernix_serve
    does: kontrakt harnlett fran R, ej fran manifest 3:s rader
      image-lane: jobbtyper, pipeline, HTTP-route, startup, referensbild, PE, familjetorn
      deklaration for ImageJob: include/infernix/image/job_helpers.h (1 forekomster matta i git show R:include/infernix/image/job_helpers.h) - efter 2026-12-31-spliten bar job_helpers.h endast ImageJob som substring i seamens familjeneutrala progress-funktion (ImageJobProgress); de qi:: derivaten (ImageJobProgressAdapterFor, ImageJobInputs) som bar substringen flyttade till plugins/image/families/qwen_image_job_helpers.h; ImageJob-recorden sjalv lever i src/models/qwen_image/image_job.h
      definition for ImageJob: src/serve/image_job_store.cpp (46 forekomster matta i git show R:src/serve/image_job_store.cpp)
      integration for ImageJob: src/serve/image_job_store.cpp (46 forekomster matta i git show R:src/serve/image_job_store.cpp)
      deklaration for image_pipeline: include/infernix/image/job_types.h (1 forekomster matta i git show R:include/infernix/image/job_types.h) - R namner token endast i en kommentarrad, 0 kodrader: inget kodbevis for porten, grinden namner paret som CONTRACT_ANCHOR_COMMENT_ONLY
      definition for image_pipeline: src/models/qwen_image/image_device_need.h (63 forekomster matta i git show 3945b5437:src/models/qwen_image/image_device_need.h; R hade 60) - referensen namner token endast i kommentarrader, 0 kodrader: inget kodbevis for porten, grinden namner paret som CONTRACT_ANCHOR_COMMENT_ONLY
      integration for image_pipeline: src/serve/image_chat_hook.cpp (1 forekomster matta i git show R:src/serve/image_chat_hook.cpp) - R namner token endast i en kommentarrad, 0 kodrader: inget kodbevis for porten, grinden namner paret som CONTRACT_ANCHOR_COMMENT_ONLY
      seed 'openai_images': ingen deklaration hittad i R (git grep -l pa R)
      definition for openai_images: src/serve/openai_images_http.cpp (6 forekomster matta i git show 3945b5437:src/serve/openai_images_http.cpp; R hade 5)
      integration for openai_images: src/serve/openai_images_http.cpp (6 forekomster matta i git show 3945b5437:src/serve/openai_images_http.cpp; R hade 5)
      integration for openai_images: src/serve/http_server.h (1 forekomster matta i git show R:src/serve/http_server.h) - R namner token endast i en kommentarrad, 0 kodrader: inget kodbevis for porten, grinden namner paret som CONTRACT_ANCHOR_COMMENT_ONLY
      deklaration for image_startup: include/infernix/image/family.h (1 forekomster matta i git show R:include/infernix/image/family.h) - R namner token endast i en kommentarrad, 0 kodrader: inget kodbevis for porten, grinden namner paret som CONTRACT_ANCHOR_COMMENT_ONLY
      definition for image_startup: apps/serve/main.cpp (2 forekomster matta i git show R:apps/serve/main.cpp)
      deklaration for start_image_lane: src/serve/image_startup.h (3 forekomster matta i git show 3945b5437:src/serve/image_startup.h)
      definition for start_image_lane: src/serve/image_startup.cpp (1 forekomster matta i git show 3945b5437:src/serve/image_startup.cpp)
      definition for ImageLane: src/serve/image_startup.cpp (7 forekomster matta i git show 3945b5437:src/serve/image_startup.cpp)
      flytt 2026-12-29, bas windows-2026.12.29: paret apps/serve/main.cpp::image_startup ar borta hos oss (0 forekomster i git grep -c --fixed-strings image_startup 3945b5437 -- apps/serve/main.cpp, grinden namner det CONTRACT_ANCHOR_TARGET och, som registrerat par, SEAMS_MANIFEST_DEFECT). Startet av lane bor i src/serve/image_startup.cpp bakom det typade anropet start_image_lane, som de tre nya paren ovan namner; main.cpp nar lane bara genom den callen, vilket ar manifest 1:s seam-rad for apps/serve/main.cpp och inte detta kontraktets ankare. Det gamla parets text star kvar for punkt (e) skull
      integration for image_startup: src/serve/http_server.h (2 forekomster matta i git show R:src/serve/http_server.h) - R namner token endast i kommentarrader, 0 kodrader: inget kodbevis for porten, grinden namner paret som CONTRACT_ANCHOR_COMMENT_ONLY
      deklaration for reference_image: include/infernix/image/job_helpers.h (1 forekomster matta i git show R:include/infernix/image/job_helpers.h) - efter spliten bar job_helpers.h endast reference_image som substring i den familjeneutrala referensloopen (append_reference_image_planes); de qi:: kopierade append_reference_block(s) flyttade till plugins/image/families/qwen_image_job_helpers.h
      definition for reference_image: src/models/qwen_image/image_device_need.h (12 forekomster matta i git show R:src/models/qwen_image/image_device_need.h)
      integration for reference_image: src/serve/reference_image.h (2 forekomster matta i git show R:src/serve/reference_image.h)
      deklaration for prompt_enhancer: include/infernix/image/family.h (1 forekomster matta i git show R:include/infernix/image/family.h)
      definition for prompt_enhancer: plugins/image/serve/image_module.cpp (11 forekomster matta i git show R:plugins/image/serve/image_module.cpp)
      integration for prompt_enhancer: src/serve/image_generation_service.cpp (11 forekomster matta i git show R:src/serve/image_generation_service.cpp)
      seed 'qwen_image_2_1': ingen integration hittad i R (git grep -l pa R)
      deklaration for qwen_image_2_1: include/infernix/image/family.h (3 forekomster matta i git show R:include/infernix/image/family.h)
      definition for qwen_image_2_1: plugins/image/families/qwen_image_2_1.cpp (12 forekomster matta i git show R:plugins/image/families/qwen_image_2_1.cpp)
      target infernix_serve: genererad metadata infernix_serve.vcxproj namner src/serve/image_job_store.cpp

## Grindkommandon

Grinden ar port-worktradets kopia av `tools/check_image_seams.py` (vastra
check_image_seams.py fran R avvisar 4-indragsformatet med exit 2). Kallet ar
formellt; forra korningar och exitkoder sta i Task 3-rapporten.

```
git -C "<donor>" worktree add --detach "%LOCALAPPDATA%/InfernixPort/<namn>" b42fd2a07d514e5b7953ce931f5d2dd61d7a9c67
py -3.13 -I "<port>/tools/check_image_seams.py" --offline --no-copy-set \
    --manifest "<port>/docs/maintainer/fork-only-files.md" \
    --upstream windows-2026.12.29 --ours 3945b5437a9c0f4fe5df9c2251b5a06558b86c8c \
    --repo-root "%LOCALAPPDATA%/InfernixPort/<namn>"
git -C "<donor>" worktree remove "%LOCALAPPDATA%/InfernixPort/<namn>"
```

Inventariet ar slutet nar grinden skriver `missing=0 unexpected=0` och
`ours-only ok=<antal familjerader> missing=1 skipped=0`, och nar bada kontrakten har en
egen rad (`feature=clamp` och `feature=image`) i utskriften.

Bas windows-2026.12.29, denna korningens baslinje (matt 2026-12-29 i
`.agent/upstream-check/t53-seam-gate-1229-2.log.txt`, kommandot i `## Grindkommandon` ovan
med `--upstream windows-2026.12.29 --ours 3945b5437`): `ordinary=191 exempt=252 total
expected=192 verified=190 missing=0 unexpected=1` och `ours-only ok=190 missing=1
skipped=0`. De 191 ar antalet familjerader pa denna basen (matt med grindens egen parser;
pa 12.11-basen var det 210, skillnaden ar de 19 strukna raderna i stycket `## Strukna
rader for basen windows-2026.12.29`). Den enda `BROKEN ours-only` ar apps/image/main.cpp
(`file absent at 3945b5437`, agarens parkerade produktbeslut, raden far sta) och den ar
ocksa den enda `UNEXPECTED inventory`. De tva ankare-undantagen skrev `PASS exempt` med
sina SHA-256 mot 3945b5437. Kontrakten skriver 15 `MISSING contract-target`-rader: 7 for
clamp och 8 for image, varav 7 ar `CONTRACT_ANCHOR_COMMENT_ONLY` (de sju levererade paren
som referensen bara bar i kommentarer, grindens egen lista, `pairs=7` i
`contract-target-comment-only`) och 8 ar par som referensen 3945b5437 inte bar alls (se
stycket om kontrakten nedan).
Korningen avslutar med `SEAMS_ERROR: 8 inventory defect(s)` och `VERDICT: manifest
unusable (exit 2)` for de 8 registrerade paren; det ar grindens registrerade parlista,
inte manifestet, som maste uppdateras av agaren for att basen ska ga att certifiera.

Bas windows-2026.12.11, den levererade (for following): `ordinary=210 exempt=252 total
expected=211 verified=208 missing=0 unexpected=1`, `ours-only ok=208 missing=2`, dar de tva
ar apps/image/main.cpp (BROKEN, agarens parkerade beslut) och
tests/models/qwen_image/test_image_budget_host.cpp (MISSING ankaret shared_bytes), och den
levererade baslinjen for de tva kontrakten ar 9 `MISSING contract-target`-rader.

Det kommandot ar `--no-copy-set`: kopieringslistan hoer port-tradet till, och en
verifiering av en avbild av R ska inte lamna en korning med en copy-set den inte
bad om. Kopieringslistans egna kontroller (den fysiska listan lane-porten bar med
sig) hoer till den uttryckliga kallelsen, som ocksa ar den mynande:

```
py -3.13 -I "<port>/tools/check_image_seams.py" --offline \
    --copy-set "<port>/docs/maintainer/image-lane.copy-set.json" \
    --manifest "<port>/docs/maintainer/fork-only-files.md" \
    --upstream windows-2026.12.11 --ours b42fd2a07d514e5b7953ce931f5d2dd61d7a9c67 \
    --repo-root "%LOCALAPPDATA%/InfernixPort/<namn>"
```

Bada kommandon maste ga i 0. Under `--no-copy-set` skriver grinden varje copy-set-
kontroll som `SKIP` med anledning (undantagens medlemskap, kompletthet,
byggfilernas beroendestangning) - aldrig som en pass. Manifest 2 har sin egen
sektion `## Undantagna fran ankare` (de 41 keep-ours-filerna) och dess grindkorning
mater 41 `PASS exempt`-poster utover de 2 har; den korningen avger ocksa
`exit 0` med samma kommando, bara med manifest 2:s vag.

## Copy-set

`docs/maintainer/image-lane.copy-set.json` regenererades med det stodda
granssnittet (last fran filen, inte gissat):

```
py -3.13 -I -X utf8 tools/image_lane_copy_set.py --upstream windows-2026.12.29 --build-dir build-windows --write-json docs/maintainer/image-lane.copy-set.json
py -3.13 -I -X utf8 tools/image_lane_copy_set.py --upstream windows-2026.12.29 --build-dir build-windows --check
```

Kordraden for denna basen, matt 2026-12-29 i portarbetskatalogen
`.agent/upstream-check/t49-upstream`: `VERDICT: copy set is current (140 files)`, och
JSON-nyckeln `upstream` star da till 41feea0418d67dd6e6e9ae6c910bc43ec78fa2e3, basen
windows-2026.12.29. Innan regenereringen, mot den gamla JSON som var skriven for
windows-2026.12.11 (3c059182da80d2079b2fcb172880497d454b3c36), skrev samma kommando en
lang radie av `COPYSET_STALE: <sokvag> is listed but no longer reached by the lane` for
varje fil 12.29 nu ager, och `VERDICT: copy set is out of date`.

  generatorn, bas windows-2026.12.29      : 140 filer, 140 unika namn (matt 2026-12-29 i
    t49-upstream, dar build-windows finns konfigurerat med 421 vcxproj-filer; generatorn
    laser sina mal ur de genererade filerna, sa utan konfigurerat build-dir avbryts den
    med "no build directory ...: configure it first"). Talet gallde 12.11-basen var 187
    i donorns byggda trader och 188 i den kommitterade JSON.
  varav ej i R                           : 9 av de 140 posterna finns inte i R
    (matt per post med git cat-file -e b42fd2a07d51:<sokvag>):
    `tests/models/qwen4_exp/test_image_interlude_hostpin_real.cu`,
    `tests/models/qwen4_exp/test_image_interlude_pause_resume_real.cu`,
    `tests/port/test_check_manifest_set.py`, `tests/port/test_copy_set_completeness.py`,
    `tests/port/test_ours_only_gate.py`, `tests/prompt_enhancer/test_pe_worker_leak_chain.py`,
    `tests/prompt_enhancer/test_pe_worker_release_parameters.py`,
    `tests/prompt_enhancer/test_pe_worker_token_budget.py`,
    `tests/runtime/test_image_host_pin_lease_facade.cpp`. De ar inte arbetstradets namn pa
    R-filer: de ar filer som lane-omgangen 2026-12-28/29 skrev, aldrig fanns i donorn, och
    som darfor bara existerar hos oss. De ar alla i den tillagda listan for denna basen och
    har sin familjerad har, sa porten bar dem med sig via copy-set och via sin egen rad.
    Pa 12.11-basen var motsvarande avvikelse 8 poster som bara fanns under ett annat namn i
    R (`tests/models/qwen4/*` hos oss, `tests/models/qwen4_exp/*` i R), namnda per sokvag i
    JSON-nyckeln `note`, aldrig i `files`.

Avvikelse som inte ar tyst rensad (matt, per fil):

  - 161 av de 191 inventarierna ar byggnadsingresser (samma suffix- och
    namnpredikat som grinden sjalv anvander, BUILD_INPUT_SUFFIXES/BUILD_INPUT_NAMES i
    tools/check_image_seams.py, matt 2026-12-29 med grindens egen parser pa denna basen);
    98 av dem ar copy-set-poster, 63 ar det inte. De 63 ar den forvantade halvan: copy-set
    ar listan av filer som inte finns uppstroms, och en byggnadsingress som uppstroms ager
    (CMakeLists, en uppstroms kalla lane lagger en leg i) kan aldrig sta dar - den ags av
    manifest 2. Med `--no-copy-set`, som denna korningen kor, rapporterar grinden hela
    copy-set-halven som SKIP/UNCHECKED med antal, aldrig som pass. Pa 12.11-basen var
    talen 175 av 210, 161 copy-set-poster och 14 inte.
  - De tva featurekontrakten namner 20 required_files tillsammans: clamp 5, image 15
    (matt 2026-12-29 efter att clamp fick include/infernix/types/options.h och image fick
    src/serve/image_startup.h och src/serve/image_startup.cpp; grindens egen parser mater
    ocksa 2 kontrakt - inte 1).


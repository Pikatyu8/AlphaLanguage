# AlphaLanguage 2K Lexicon (Phonosemantic + CEFR A1-B1 + Google Books Zipf)

- **Total lexical roots:** 2214
- **Grammar markers (u-prefix):** 29
- **Syllable inventory (33):** `a, e, i, o, ka, ke, ki, ko, ma, me, mi, mo, na, ne, ni, no, ra, re, ri, ro, sa, se, si, so, ta, te, ti, to, la, le, li, lo, u`
- **Rules:** Content roots NEVER contain `u` and NEVER contain 3+ consecutive vowels. First syllable encodes POS & semantic class.

## Phonosemantic Prefixes (All 32 Content Syllables)

| Prefix | Key | POS Group | Role | Examples |
|---|---|---|---|---|
| `a-` | `fn_rel` | function | Preposition / Conjunction | relation glue: of, to, in, and, but, if, because |
| `e-` | `adv_space_time` | adverb | Space / Time / Sector | deixis, compass sectors, time-of-day, positions |
| `i-` | `fn_ref` | function | Pronoun / Det / Num / Wh | pronouns, determiners, numbers, who/what/which/where |
| `o-` | `fn_aux` | function | Modal / Auxiliary | be, have, do, will, can, would, must, should |
| `ra-` | `verb_motion` | verb | Motion / Change Verb | go, come, move, flow, rise, change, grow, stop |
| `re-` | `verb_mind` | verb | Mind / Speech / Sense Verb | think, know, see, hear, say, learn, scan, ask |
| `ri-` | `verb_action` | verb | Action Verb (default) | repair, cool, unlock, purge, reboot, make, work |
| `ro-` | `verb_state` | verb | State / Relation Verb | remain, appear, seem, need, own, keep, depend |
| `ta-` | `noun_object` | noun | Physical Object / Material | book, food, metal, body parts, everyday items |
| `te-` | `noun_tech` | noun | Tech / Device / Machine | valve, gate, sensor, core, tank, relay, computer |
| `ti-` | `noun_nature` | noun | Nature / Weather / Terrain | forest, tree, river, mountain, rain, wind, water |
| `to-` | `noun_place` | noun | Place / Building / Area | house, city, country, room, road, school, office |
| `ka-` | `noun_abstract` | noun | Abstract Concept (default) | idea, life, power, peace, art, purpose, state |
| `ke-` | `noun_system` | noun | Science / Info / System | system, data, logic, intelligence, language, model |
| `ki-` | `noun_event` | noun | Event / Process / Time | action, war, trip, test, problem, period, year |
| `ko-` | `noun_unit` | noun | Unit / Law / Measure | number, amount, rate, price, law, policy, type |
| `na-` | `agent_person` | noun | Person / Human Role | man, woman, child, family, worker, engineer |
| `ne-` | `agent_bio` | noun | Animal / Organism | animal, dog, cat, bird, fish, insect, cell |
| `ni-` | `agent_ai` | noun | AI / Robot / Drone / Agent | drone, robot, ai, bot, autonomous agent, android |
| `no-` | `agent_group` | noun | Group / Organization | group, team, company, government, society |
| `sa-` | `adj_color` | adjective | Color / Signal / Light | red, blue, green, gold, white, black, bright |
| `se-` | `adj_size` | adjective | Size / Shape / Dimension | tiny, small, large, huge, wide, tall, long |
| `si-` | `adj_cond` | adjective | Condition / Physical State | broken, jammed, leaking, offline, hot, cold, wet |
| `so-` | `adj_sensory` | adjective | Sensory / Material | soft, hard, smooth, sweet, wild, wooden, metal |
| `la-` | `adj_value` | adjective | Value / Quality (default) | good, bad, great, important, useful, rich, fair |
| `le-` | `adj_mental` | adjective | Mental / Synthetic / Modal | artificial, virtual, true, possible, smart, calm |
| `li-` | `adj_time` | adjective | Age / Novelty / Order | new, old, ancient, rare, usual, first, last |
| `lo-` | `adj_scope` | adjective | Scope / Social / Spatial | local, global, social, public, legal, same |
| `ma-` | `adv_manner` | adverb | Manner Adverb (default) | general adverbs of manner (-ly) |
| `me-` | `adv_degree` | adverb | Degree / Focus Adverb | very, too, more, only, just, even, still, yet |
| `mi-` | `adv_freq` | adverb | Frequency / Aspect Adverb | always, never, often, again, ever, soon, once |
| `mo-` | `adv_logic` | adverb | Logical / Discourse | therefore, however, thus, perhaps, finally |

## Productive Grammar Markers

| Key | Marker | Group | Meaning |
|---|---|---|---|
| `NEG` | `u` | Polarity | not / negation |
| `PAST` | `uka` | Tense | past tense |
| `PRES` | `uke` | Tense | present tense |
| `FUT` | `uki` | Tense | future tense |
| `PROG` | `uko` | Tense | ongoing / progressive |
| `PERF` | `uma` | Tense | completed / perfect |
| `COND` | `ume` | Tense | conditional / would |
| `SOME` | `umi` | Number | some |
| `NONE` | `umo` | Number | none / zero |
| `SG` | `ula` | Number | singular (1) |
| `DU` | `ule` | Number | dual (2) |
| `PL` | `uli` | Number | plural (many) |
| `ALL` | `ulo` | Number | all / every |
| `REL_1_1` | `uta` | Arity | one-to-one (1:1) |
| `REL_1_N` | `ute` | Arity | one-to-many (1:N) |
| `REL_N_1` | `uti` | Arity | many-to-one (N:1) |
| `REL_N_M` | `uto` | Arity | many-to-many (N:M) |
| `DECL` | `usa` | Mood | declarative statement |
| `Q` | `use` | Mood | question marker |
| `IMP` | `usi` | Mood | command / imperative |
| `PASS` | `uso` | Voice | passive voice (obj -> subj) |
| `VERB` | `ura` | Derive | verbalizer (make verb) |
| `NOM` | `ure` | Derive | nominalizer (make noun) |
| `ADJ` | `uri` | Derive | adjectivizer (make adj) |
| `ADV` | `uro` | Derive | adverbializer (make adv) |
| `AGT` | `una` | Role | agent / subject role |
| `PAT` | `une` | Role | patient / object role |
| `CAUS` | `uni` | Role | cause / condition role |
| `TGT` | `uno` | Role | target / destination role |

## Lexical Roots (Sorted by Real Frequency)

| Rank | AlphaLang | English | POS | SemClass | CEFR | Google Freq | Other POS (derive) |
|---:|---|---|---|---|---|---:|---|
| 1 | `a` | of | preposition | `fn_rel` | A1 | 56,714,371,798 |  |
| 2 | `ae` | and | conjunction | `fn_rel` | A1 | 41,046,370,216 |  |
| 3 | `ai` | to | preposition | `fn_rel` | A1 | 34,424,370,945 | infinitive-to |
| 4 | `ao` | in | preposition | `fn_rel` | A1 | 30,289,691,557 | adverb |
| 5 | `aka` | that | conjunction | `fn_rel` | A1 | 13,817,006,267 | determiner, pronoun |
| 6 | `ake` | for | preposition | `fn_rel` | A1 | 13,530,602,566 | conjunction |
| 7 | `aki` | as | preposition | `fn_rel` | A1 | 9,617,641,572 | conjunction |
| 8 | `i` | it | pronoun | `fn_ref` | A1 | 9,013,579,248 | noun |
| 9 | `ako` | with | preposition | `fn_rel` | A1 | 9,005,959,689 |  |
| 10 | `ama` | on | preposition | `fn_rel` | A1 | 8,970,877,634 | adverb |
| 11 | `o` | be | be-verb | `fn_aux` | A1 | 8,954,883,980 |  |
| 12 | `ame` | by | preposition | `fn_rel` | A1 | 8,896,034,030 |  |
| 13 | `ami` | or | conjunction | `fn_rel` | A1 | 7,207,554,851 |  |
| 14 | `ia` | this | pronoun | `fn_ref` | A1 | 6,932,062,376 | determiner |
| 15 | `ie` | i | pronoun | `fn_ref` | A1 | 6,692,518,866 |  |
| 16 | `amo` | at | preposition | `fn_rel` | A1 | 6,231,852,603 |  |
| 17 | `ana` | from | preposition | `fn_rel` | A1 | 6,221,448,966 |  |
| 18 | `io` | he | pronoun | `fn_ref` | A1 | 5,678,695,326 |  |
| 19 | `ika` | which | pronoun | `fn_ref` | A1 | 4,981,322,830 | determiner |
| 20 | `oa` | have | have-verb | `fn_aux` | A1 | 4,829,347,270 |  |
| 21 | `ike` | his | pronoun | `fn_ref` | A1 | 4,675,505,003 | determiner |
| 22 | `ane` | but | conjunction | `fn_rel` | A1 | 4,021,393,871 | preposition |
| 23 | `iki` | you | pronoun | `fn_ref` | A1 | 3,973,755,323 |  |
| 24 | `iko` | we | pronoun | `fn_ref` | A1 | 3,542,718,764 |  |
| 25 | `ima` | they | pronoun | `fn_ref` | A1 | 3,512,813,108 |  |
| 26 | `ime` | all | pronoun | `fn_ref` | A1 | 3,394,667,224 | adverb, determiner |
| 27 | `imi` | one | determiner | `fn_ref` | A1 | 3,392,700,003 | number, pronoun |
| 28 | `imo` | their | determiner | `fn_ref` | A1 | 3,032,618,217 |  |
| 29 | `oe` | will | modal auxiliary | `fn_aux` | A1 | 2,936,793,263 |  |
| 30 | `oi` | can | modal auxiliary | `fn_aux` | A1 | 2,748,061,992 | noun |
| 31 | `e` | there | adverb | `adv_space_time` | A1 | 2,674,915,829 |  |
| 32 | `ina` | other | determiner | `fn_ref` | A1 | 2,629,145,980 | pronoun |
| 33 | `ani` | if | conjunction | `fn_rel` | A1 | 2,615,630,671 |  |
| 34 | `oka` | would | modal auxiliary | `fn_aux` | A1 | 2,533,329,252 |  |
| 35 | `ine` | her | pronoun | `fn_ref` | A1 | 2,470,517,316 | determiner |
| 36 | `ini` | more | pronoun | `fn_ref` | A1 | 2,458,502,026 | adverb, determiner |
| 37 | `oke` | may | noun | `fn_aux` | A1 | 2,428,409,593 | modal auxiliary |
| 38 | `ino` | when | adverb | `fn_ref` | A1 | 2,313,268,400 | conjunction |
| 39 | `ira` | its | pronoun | `fn_ref` | A1 | 2,249,955,561 | determiner |
| 40 | `ma` | no | adverb | `adv_manner` | A1 | 2,208,763,856 | determiner |
| 41 | `ire` | these | pronoun | `fn_ref` | A1 | 2,208,513,166 | determiner |
| 42 | `li` | new | adjective | `adj_time` | A1 | 2,197,930,489 |  |
| 43 | `iri` | she | pronoun | `fn_ref` | A1 | 2,190,161,966 |  |
| 44 | `iro` | such | pronoun | `fn_ref` | A2 | 2,186,808,313 | determiner |
| 45 | `ano` | so | conjunction | `fn_rel` | A1 | 2,177,146,154 | adverb |
| 46 | `isa` | who | pronoun | `fn_ref` | A1 | 2,133,288,380 |  |
| 47 | `ki` | time | noun | `noun_event` | A1 | 2,084,771,011 |  |
| 48 | `ara` | than | conjunction | `fn_rel` | A1 | 2,048,459,532 | preposition |
| 49 | `ise` | any | pronoun | `fn_ref` | A1 | 2,040,368,738 | determiner |
| 50 | `oki` | do | do-verb | `fn_aux` | A1 | 1,945,827,992 |  |
| 51 | `isi` | what | pronoun | `fn_ref` | A1 | 1,869,923,431 | determiner |
| 52 | `iso` | some | pronoun | `fn_ref` | A1 | 1,857,339,526 | determiner |
| 53 | `me` | also | adverb | `adv_degree` | A1 | 1,846,787,835 |  |
| 54 | `mae` | about | adverb | `adv_manner` | A1 | 1,834,696,397 | preposition |
| 55 | `la` | only | adjective | `adj_value` | A1 | 1,811,073,005 | adverb |
| 56 | `are` | into | preposition | `fn_rel` | A1 | 1,780,174,081 |  |
| 57 | `ea` | out | adverb | `adv_space_time` | A1 | 1,779,814,446 |  |
| 58 | `ita` | two | number | `fn_ref` | A1 | 1,760,721,766 |  |
| 59 | `ite` | my | determiner | `fn_ref` | A1 | 1,648,525,091 |  |
| 60 | `ari` | up | preposition | `fn_rel` | A1 | 1,643,595,521 | adverb |
| 61 | `iti` | them | pronoun | `fn_ref` | A1 | 1,636,431,710 |  |
| 62 | `ito` | him | pronoun | `fn_ref` | A1 | 1,567,761,692 |  |
| 63 | `lia` | first | adjective | `adj_time` | A1 | 1,555,695,986 | adverb |
| 64 | `re` | see | verb | `verb_mind` | A1 | 1,506,494,062 |  |
| 65 | `ka` | state | noun | `noun_abstract` | A2 | 1,499,880,116 |  |
| 66 | `ila` | our | determiner | `fn_ref` | A1 | 1,485,308,407 |  |
| 67 | `aro` | under | preposition | `fn_rel` | A1 | 1,476,107,070 |  |
| 68 | `oko` | should | modal auxiliary | `fn_aux` | A1 | 1,454,449,832 |  |
| 69 | `oma` | could | modal auxiliary | `fn_aux` | A1 | 1,366,501,804 |  |
| 70 | `asa` | after | preposition | `fn_rel` | A1 | 1,356,288,874 | adverb, conjunction |
| 71 | `ei` | then | adverb | `adv_space_time` | A1 | 1,315,721,270 |  |
| 72 | `ase` | over | preposition | `fn_rel` | A1 | 1,286,864,438 | adverb |
| 73 | `asi` | between | preposition | `fn_rel` | A1 | 1,282,564,080 |  |
| 74 | `ile` | most | determiner | `fn_ref` | A1 | 1,265,471,424 | adverb, pronoun |
| 75 | `ili` | your | determiner | `fn_ref` | A1 | 1,256,224,068 |  |
| 76 | `ilo` | me | pronoun | `fn_ref` | A1 | 1,251,278,558 |  |
| 77 | `ri` | work | verb | `verb_action` | A1 | 1,221,997,642 | noun |
| 78 | `iaka` | where | adverb | `fn_ref` | A1 | 1,205,532,006 | conjunction |
| 79 | `iake` | each | pronoun | `fn_ref` | A1 | 1,170,503,345 | determiner |
| 80 | `mea` | very | adverb | `adv_degree` | A1 | 1,140,656,991 |  |
| 81 | `aso` | through | preposition | `fn_rel` | A1 | 1,130,297,161 | adverb |
| 82 | `eo` | now | adverb | `adv_space_time` | A1 | 1,128,756,124 |  |
| 83 | `kia` | year | noun | `noun_event` | A1 | 1,128,683,315 |  |
| 84 | `ria` | use | verb | `verb_action` | A1 | 1,120,024,103 | noun |
| 85 | `iaki` | those | pronoun | `fn_ref` | A1 | 1,119,615,138 | determiner |
| 86 | `iako` | many | pronoun | `fn_ref` | A1 | 1,119,098,725 | determiner |
| 87 | `ome` | shall | modal auxiliary | `fn_aux` | A2 | 1,085,732,827 |  |
| 88 | `rea` | like | verb | `verb_mind` | A1 | 1,085,140,895 | conjunction, preposition |
| 89 | `lae` | well | adjective | `adj_value` | A1 | 1,079,792,494 | adverb |
| 90 | `lo` | same | adjective | `adj_scope` | A1 | 1,064,638,104 | adverb, pronoun |
| 91 | `omi` | must | modal auxiliary | `fn_aux` | A1 | 1,061,323,372 |  |
| 92 | `ata` | because | conjunction | `fn_rel` | A1 | 1,043,003,421 |  |
| 93 | `lai` | used | adjective | `adj_value` | A2 | 1,041,025,141 |  |
| 94 | `mai` | before | adverb | `adv_manner` | A1 | 1,020,626,348 | conjunction, preposition |
| 95 | `na` | people | noun | `agent_person` | A1 | 1,011,661,010 |  |
| 96 | `kae` | general | noun | `noun_abstract` | B1 | 987,349,988 | adjective |
| 97 | `ko` | part | noun | `noun_unit` | A2 | 983,523,214 |  |
| 98 | `iama` | how | adverb | `fn_ref` | A1 | 981,533,225 |  |
| 99 | `mei` | even | adverb | `adv_degree` | A2 | 959,830,904 | adjective |
| 100 | `ate` | during | preposition | `fn_rel` | A2 | 947,224,271 |  |
| 101 | `mao` | both | adverb | `adv_manner` | A1 | 928,735,486 | determiner, pronoun |
| 102 | `koa` | number | noun | `noun_unit` | A1 | 906,108,396 |  |
| 103 | `ke` | system | noun | `noun_system` | A2 | 889,598,254 |  |
| 104 | `meo` | much | adverb | `adv_degree` | A1 | 882,211,176 | determiner, pronoun |
| 105 | `kie` | case | noun | `noun_event` | A1 | 880,788,719 |  |
| 106 | `ati` | per | preposition | `fn_rel` | B1 | 875,365,863 |  |
| 107 | `kai` | way | noun | `noun_abstract` | A1 | 870,571,835 |  |
| 108 | `iame` | three | number | `fn_ref` | A1 | 870,550,880 |  |
| 109 | `rie` | make | verb | `verb_action` | A1 | 869,713,222 |  |
| 110 | `ato` | upon | preposition | `fn_rel` | A2 | 862,553,023 |  |
| 111 | `no` | public | noun | `agent_group` | A2 | 861,976,509 | adjective |
| 112 | `koe` | section | noun | `noun_unit` | A1 | 844,168,650 |  |
| 113 | `kao` | life | noun | `noun_abstract` | A1 | 843,510,564 |  |
| 114 | `mo` | however | adverb | `adv_logic` | A2 | 839,303,627 |  |
| 115 | `kake` | act | noun | `noun_abstract` | A2 | 833,717,876 | verb |
| 116 | `ti` | water | noun | `noun_nature` | A1 | 821,509,941 |  |
| 117 | `noa` | government | noun | `agent_group` | A2 | 813,754,678 |  |
| 118 | `lao` | good | adjective | `adj_value` | A1 | 807,149,959 |  |
| 119 | `kio` | day | noun | `noun_event` | A1 | 794,909,480 |  |
| 120 | `ala` | while | conjunction | `fn_rel` | A2 | 792,211,936 | noun |
| 121 | `se` | high | adjective | `adj_size` | A1 | 792,181,661 | adverb |
| 122 | `koi` | order | noun | `noun_unit` | A1 | 789,980,698 | verb |
| 123 | `sea` | long | adjective | `adj_size` | A1 | 777,494,390 | adverb |
| 124 | `koka` | law | noun | `noun_unit` | A2 | 777,066,290 |  |
| 125 | `meka` | just | adverb | `adv_degree` | A1 | 775,770,714 |  |
| 126 | `nae` | man | noun | `agent_person` | A1 | 761,109,875 |  |
| 127 | `ale` | without | preposition | `fn_rel` | A2 | 753,340,314 |  |
| 128 | `tia` | world | noun | `noun_nature` | A1 | 750,751,432 |  |
| 129 | `iami` | us | pronoun | `fn_ref` | A1 | 749,806,061 |  |
| 130 | `laka` | right | adjective | `adj_value` | A1 | 745,977,046 | adverb, noun |
| 131 | `to` | court | noun | `noun_place` | A2 | 745,510,495 |  |
| 132 | `rio` | service | verb | `verb_action` | B1 | 730,210,365 | noun |
| 133 | `lake` | great | adjective | `adj_value` | A1 | 729,864,725 |  |
| 134 | `ali` | within | preposition | `fn_rel` | A2 | 723,316,797 |  |
| 135 | `loa` | national | adjective | `adj_scope` | A2 | 723,034,306 |  |
| 136 | `kea` | information | noun | `noun_system` | A1 | 721,279,869 |  |
| 137 | `noe` | company | noun | `agent_group` | A2 | 714,743,021 |  |
| 138 | `eka` | here | adverb | `adv_space_time` | A1 | 714,424,488 |  |
| 139 | `laki` | own | adjective | `adj_value` | A1 | 696,791,700 | pronoun, verb |
| 140 | `kaki` | back | noun | `noun_abstract` | A1 | 692,163,030 | adjective, adverb, verb |
| 141 | `alo` | against | preposition | `fn_rel` | A2 | 690,054,117 |  |
| 142 | `lako` | given | adjective | `adj_value` | A2 | 679,120,199 |  |
| 143 | `rei` | know | verb | `verb_mind` | A1 | 676,064,435 |  |
| 144 | `kika` | development | noun | `noun_event` | B1 | 668,460,006 |  |
| 145 | `iamo` | another | determiner | `fn_ref` | A1 | 666,273,891 | pronoun |
| 146 | `eke` | down | adverb | `adv_space_time` | A1 | 662,408,865 | preposition |
| 147 | `aeka` | since | preposition | `fn_rel` | A2 | 661,267,455 | conjunction |
| 148 | `kako` | power | noun | `noun_abstract` | A2 | 660,908,399 |  |
| 149 | `toa` | school | noun | `noun_place` | A1 | 649,533,727 |  |
| 150 | `toe` | university | noun | `noun_place` | A2 | 648,596,436 |  |
| 151 | `rika` | take | verb | `verb_action` | A1 | 643,059,614 | noun |
| 152 | `sei` | small | adjective | `adj_size` | A1 | 631,269,734 |  |
| 153 | `kama` | present | noun | `noun_abstract` | A1 | 629,471,832 | adjective |
| 154 | `toi` | place | noun | `noun_place` | A1 | 625,920,310 | verb |
| 155 | `seo` | little | adjective | `adj_size` | A1 | 622,718,507 | adverb, determiner, pronoun |
| 156 | `koke` | total | noun | `noun_unit` | B1 | 620,374,152 | adjective |
| 157 | `lama` | following | adjective | `adj_value` | A1 | 618,716,972 |  |
| 158 | `loe` | different | adjective | `adj_scope` | A1 | 615,893,003 |  |
| 159 | `seka` | large | adjective | `adj_size` | A1 | 615,007,087 |  |
| 160 | `toka` | house | noun | `noun_place` | A1 | 614,992,397 |  |
| 161 | `kei` | research | noun | `noun_system` | A2 | 609,646,142 |  |
| 162 | `meke` | less | adverb | `adv_degree` | A2 | 604,836,640 | determiner, pronoun |
| 163 | `lame` | second | adjective | `adj_value` | A1 | 597,381,157 | adverb, noun, pronoun |
| 164 | `toke` | city | noun | `noun_place` | A1 | 596,565,200 |  |
| 165 | `si` | still | adjective | `adj_cond` | A1 | 593,748,193 | adverb |
| 166 | `omo` | might | modal auxiliary | `fn_aux` | A2 | 586,771,242 |  |
| 167 | `kame` | control | noun | `noun_abstract` | A2 | 584,746,968 | verb |
| 168 | `koki` | point | noun | `noun_unit` | A1 | 583,659,837 | verb |
| 169 | `kami` | business | noun | `noun_abstract` | A1 | 582,380,232 |  |
| 170 | `koma` | form | noun | `noun_unit` | A1 | 578,076,735 | verb |
| 171 | `rike` | get | verb | `verb_action` | A1 | 578,013,838 |  |
| 172 | `iana` | every | determiner | `fn_ref` | A1 | 574,359,763 |  |
| 173 | `loi` | social | adjective | `adj_scope` | A1 | 571,030,738 |  |
| 174 | `keo` | report | noun | `noun_system` | A2 | 567,551,783 | verb |
| 175 | `noi` | committee | noun | `agent_group` | A2 | 564,674,164 |  |
| 176 | `iane` | last | pronoun | `fn_ref` | A2 | 563,746,983 | adverb, determiner, verb |
| 177 | `meki` | too | adverb | `adv_degree` | A1 | 555,024,092 |  |
| 178 | `toki` | area | noun | `noun_place` | A2 | 553,976,941 |  |
| 179 | `noka` | group | noun | `agent_group` | A1 | 553,873,934 | verb |
| 180 | `kamo` | end | noun | `noun_abstract` | A1 | 553,016,244 | verb |
| 181 | `riki` | set | verb | `verb_action` | A1 | 552,051,543 | noun |
| 182 | `noke` | department | noun | `agent_group` | B1 | 547,334,563 |  |
| 183 | `lie` | old | adjective | `adj_time` | A1 | 546,981,689 |  |
| 184 | `reo` | study | verb | `verb_mind` | A1 | 543,077,172 | noun |
| 185 | `reka` | think | verb | `verb_mind` | A1 | 533,138,753 |  |
| 186 | `kome` | value | noun | `noun_unit` | A2 | 530,673,050 |  |
| 187 | `lami` | important | adjective | `adj_value` | A1 | 529,703,351 |  |
| 188 | `keka` | fact | noun | `noun_system` | A2 | 526,604,311 |  |
| 189 | `ra` | go | verb | `verb_motion` | A1 | 524,589,538 | noun |
| 190 | `ona` | need | modal auxiliary | `fn_aux` | A1 | 519,192,079 | verb |
| 191 | `te` | table | noun | `noun_tech` | A1 | 517,276,010 |  |
| 192 | `keki` | education | noun | `noun_system` | A2 | 517,246,574 |  |
| 193 | `rae` | come | verb | `verb_motion` | A1 | 513,280,415 |  |
| 194 | `kike` | period | noun | `noun_event` | A1 | 509,886,546 |  |
| 195 | `keko` | program | noun | `noun_system` | A1 | 507,692,227 | verb |
| 196 | `toko` | office | noun | `noun_place` | A1 | 504,026,100 |  |
| 197 | `kiko` | war | noun | `noun_event` | A1 | 500,552,408 |  |
| 198 | `lamo` | off | adjective | `adj_value` | A1 | 499,253,456 | adverb, preposition |
| 199 | `reke` | say | verb | `verb_mind` | A1 | 497,874,002 |  |
| 200 | `kana` | interest | noun | `noun_abstract` | A2 | 497,821,889 | verb |
| 201 | `iani` | few | determiner | `fn_ref` | A2 | 489,597,989 | pronoun |
| 202 | `noki` | board | noun | `agent_group` | A1 | 489,584,718 | verb |
| 203 | `kane` | health | noun | `noun_abstract` | A1 | 488,277,120 |  |
| 204 | `eki` | above | adverb | `adv_space_time` | A1 | 488,173,053 | adjective, preposition |
| 205 | `mi` | never | adverb | `adv_freq` | A1 | 487,200,953 |  |
| 206 | `komi` | line | noun | `noun_unit` | A1 | 486,982,421 |  |
| 207 | `moa` | thus | adverb | `adv_logic` | B1 | 486,014,473 |  |
| 208 | `toma` | country | noun | `noun_place` | A2 | 484,269,534 |  |
| 209 | `le` | possible | adjective | `adj_mental` | A2 | 480,433,659 |  |
| 210 | `aeke` | whether | conjunction | `fn_rel` | B1 | 480,010,934 |  |
| 211 | `aeki` | until | preposition | `fn_rel` | A1 | 477,629,225 | conjunction |
| 212 | `kema` | process | noun | `noun_system` | B1 | 477,471,210 |  |
| 213 | `mia` | again | adverb | `adv_freq` | A1 | 475,657,047 |  |
| 214 | `loka` | local | adjective | `adj_scope` | A2 | 474,192,187 |  |
| 215 | `komo` | rate | noun | `noun_unit` | A2 | 472,253,192 |  |
| 216 | `kima` | action | noun | `noun_event` | A1 | 469,707,453 |  |
| 217 | `kani` | effect | noun | `noun_abstract` | A2 | 469,677,225 |  |
| 218 | `iano` | four | number | `fn_ref` | A1 | 469,298,047 |  |
| 219 | `ta` | hand | noun | `noun_object` | A1 | 465,740,087 | verb |
| 220 | `tome` | home | noun | `noun_place` | A1 | 465,070,921 | adverb |
| 221 | `kano` | example | noun | `noun_abstract` | A1 | 464,621,879 |  |
| 222 | `keme` | question | noun | `noun_system` | A1 | 464,136,894 |  |
| 223 | `lea` | certain | adjective | `adj_mental` | A2 | 462,029,929 |  |
| 224 | `aeko` | among | preposition | `fn_rel` | A2 | 461,130,315 |  |
| 225 | `rai` | land | verb | `verb_motion` | A2 | 460,058,418 | noun |
| 226 | `lana` | further | adjective | `adj_value` | A2 | 458,617,552 | adverb |
| 227 | `riko` | give | verb | `verb_action` | A1 | 458,058,256 |  |
| 228 | `iara` | several | pronoun | `fn_ref` | A2 | 457,024,911 | determiner |
| 229 | `one` | having | have-verb | `fn_aux` | A1 | 455,977,051 |  |
| 230 | `kara` | course | noun | `noun_abstract` | A1 | 454,727,880 |  |
| 231 | `tomi` | county | noun | `noun_place` | B1 | 451,713,807 |  |
| 232 | `rao` | change | verb | `verb_motion` | A1 | 449,877,979 | noun |
| 233 | `nai` | person | noun | `agent_person` | A1 | 442,327,341 |  |
| 234 | `loke` | available | adjective | `adj_scope` | B1 | 442,193,562 |  |
| 235 | `loki` | international | adjective | `adj_scope` | A2 | 440,257,549 |  |
| 236 | `lane` | left | adjective | `adj_value` | A1 | 439,797,136 | adverb, noun |
| 237 | `kona` | level | noun | `noun_unit` | A2 | 438,975,196 | adjective |
| 238 | `nao` | president | noun | `agent_person` | B1 | 437,955,009 |  |
| 239 | `kone` | amount | noun | `noun_unit` | B1 | 437,734,555 |  |
| 240 | `rima` | figure | verb | `verb_action` | A2 | 437,544,195 | noun |
| 241 | `naka` | family | noun | `agent_person` | A1 | 435,000,732 |  |
| 242 | `eko` | far | adverb | `adv_space_time` | A2 | 433,627,093 |  |
| 243 | `aema` | although | conjunction | `fn_rel` | A2 | 432,820,446 |  |
| 244 | `mie` | often | adverb | `adv_freq` | A1 | 431,120,391 |  |
| 245 | `ro` | cost | verb | `verb_state` | A2 | 429,587,920 | noun |
| 246 | `loko` | special | adjective | `adj_scope` | A1 | 429,439,438 |  |
| 247 | `koni` | type | noun | `noun_unit` | A1 | 428,555,020 | verb |
| 248 | `loma` | economic | adjective | `adj_scope` | B1 | 425,623,615 |  |
| 249 | `aeme` | including | preposition | `fn_rel` | B1 | 425,477,336 |  |
| 250 | `kime` | production | noun | `noun_event` | A2 | 423,566,577 |  |
| 251 | `kimi` | history | noun | `noun_event` | A1 | 420,677,718 |  |
| 252 | `lei` | necessary | adjective | `adj_mental` | A2 | 419,113,206 |  |
| 253 | `reki` | find | verb | `verb_mind` | A1 | 419,005,952 |  |
| 254 | `leo` | human | adjective | `adj_mental` | A2 | 417,003,405 | noun |
| 255 | `tie` | air | noun | `noun_nature` | A2 | 416,900,565 |  |
| 256 | `kare` | south | noun | `noun_abstract` | A2 | 415,073,819 | adjective, adverb |
| 257 | `kemi` | subject | noun | `noun_system` | A1 | 413,797,442 |  |
| 258 | `aemi` | though | conjunction | `fn_rel` | A2 | 413,296,437 |  |
| 259 | `moe` | therefore | adverb | `adv_logic` | A2 | 410,347,078 |  |
| 260 | `ema` | later | adverb | `adv_space_time` | A1 | 405,620,434 |  |
| 261 | `lani` | best | adjective | `adj_value` | A1 | 405,191,856 | adverb |
| 262 | `meko` | rather | adverb | `adv_degree` | A2 | 404,867,138 |  |
| 263 | `kari` | name | noun | `noun_abstract` | A1 | 404,337,123 | verb |
| 264 | `eme` | early | adverb | `adv_space_time` | A1 | 403,959,248 | adjective |
| 265 | `kono` | percent | noun | `noun_unit` | B1 | 403,357,485 |  |
| 266 | `karo` | support | noun | `noun_abstract` | A2 | 401,239,350 | verb |
| 267 | `aemo` | provided | conjunction | `fn_rel` | B1 | 399,342,168 |  |
| 268 | `kora` | policy | noun | `noun_unit` | B1 | 397,305,349 |  |
| 269 | `kemo` | chapter | noun | `noun_system` | A2 | 396,737,616 |  |
| 270 | `kasa` | property | noun | `noun_abstract` | B1 | 394,843,100 |  |
| 271 | `tae` | book | noun | `noun_object` | A1 | 394,684,326 | verb |
| 272 | `kase` | side | noun | `noun_abstract` | A1 | 394,554,993 |  |
| 273 | `kena` | thought | noun | `noun_system` | A2 | 393,457,431 |  |
| 274 | `mio` | always | adverb | `adv_freq` | A1 | 393,231,476 |  |
| 275 | `iare` | five | number | `fn_ref` | A1 | 393,073,454 |  |
| 276 | `tio` | field | noun | `noun_nature` | A1 | 392,332,717 |  |
| 277 | `lome` | free | adjective | `adj_scope` | A1 | 391,126,355 | adverb |
| 278 | `tai` | head | noun | `noun_object` | A1 | 390,098,909 | verb |
| 279 | `lano` | due | adjective | `adj_value` | A1 | 390,038,256 |  |
| 280 | `maka` | either | adverb | `adv_manner` | A1 | 388,794,606 | conjunction, determiner, pronoun |
| 281 | `lomi` | political | adjective | `adj_scope` | A2 | 388,486,099 |  |
| 282 | `aena` | around | preposition | `fn_rel` | A1 | 388,101,918 | adverb |
| 283 | `sia` | full | adjective | `adj_cond` | A1 | 387,914,343 |  |
| 284 | `kene` | evidence | noun | `noun_system` | A2 | 386,777,564 |  |
| 285 | `mema` | yet | adverb | `adv_degree` | A1 | 386,614,280 | conjunction |
| 286 | `kasi` | result | noun | `noun_abstract` | A1 | 383,126,261 | verb |
| 287 | `noko` | society | noun | `agent_group` | A2 | 382,554,810 |  |
| 288 | `raka` | increase | verb | `verb_motion` | A2 | 381,301,666 | noun |
| 289 | `rime` | provide | verb | `verb_action` | A2 | 381,150,372 |  |
| 290 | `keni` | analysis | noun | `noun_system` | B1 | 380,625,777 |  |
| 291 | `rimi` | put | verb | `verb_action` | A1 | 380,037,435 |  |
| 292 | `seke` | low | adjective | `adj_size` | A2 | 379,880,986 | adverb |
| 293 | `iari` | least | determiner | `fn_ref` | A2 | 378,939,945 | adverb |
| 294 | `iaro` | why | adverb | `fn_ref` | A1 | 378,859,661 |  |
| 295 | `tao` | body | noun | `noun_object` | A1 | 378,036,542 |  |
| 296 | `tika` | light | noun | `noun_nature` | A1 | 377,899,903 | adjective, verb |
| 297 | `lara` | better | adjective | `adj_value` | A1 | 377,785,567 | adverb |
| 298 | `lomo` | various | adjective | `adj_scope` | B1 | 377,679,747 |  |
| 299 | `kimo` | problem | noun | `noun_event` | A1 | 375,594,728 |  |
| 300 | `kaso` | matter | noun | `noun_abstract` | A1 | 375,592,073 | verb |

> Showing top 300 of 2214 entries. Full dictionary is in `agent_wiki/lexicon_2k.json`.

| Q | request | truth | baseline | correct | cp3 | correct | change |
|---|---|---|---|---|---|---|---|
| Q01 | Find the indoor waiting area with several rows of benches. | V1 0-60 | V1 @ 45.5 | yes | V1 @ 45.5 | yes |  |
| Q02 | Show a large white bus passing through the foreground of a parking lot | V2 13.5-19.5 | V2 @ 19 | yes | V2 @ 19 | yes |  |
| Q03 | Find someone riding a bicycle between parked cars. | V2 28.5-39.5 | V2 @ 34 | yes | V2 @ 34 | yes |  |
| Q04 | Find a person seated on a pink or red bench near a window. | V1 0-60 | V1 @ 35 | yes | V1 @ 35 | yes |  |
| Q05 | Show a pedestrian walking left across the foreground after the bus and | V2 40-60 | V2 @ 51.5 | yes | V2 @ 51.5 | yes |  |
| Q06 | Find a camouflage-pattern backpack resting on a black bench. | V1 0-60 | V1 @ 31 | yes | NOT_FOUND | no | genuine match lost |
| Q07 | Show a small red fire hydrant on grass at the edge of a parking lot. | V2 0-13; V2 21-60 | V2 @ 48 | yes | NOT_FOUND | no | genuine match lost |
| Q08 | Find the silver drink dispensers on a table near the gym bleachers. | V3 0-60 | V3 @ 47 | yes | NOT_FOUND | no | genuine match lost |
| Q09 | Find the orange snack packets on a folding table near lockers. | V4 0-60 | V4 @ 51 | yes | V4 @ 51 | yes |  |
| Q10 | Show a person in a red top standing on the wooden gym floor to the lef | V3 0-13 | V3 @ 8.5 | yes | V3 @ 8.5 | yes |  |
| Q11 | Find a person in a black jacket, green shoes and a high bun bending ov | V4 26-35.5 | V4 @ 27.5 | yes | V4 @ 27.5 | yes |  |
| Q12 | Find someone in light blue reaching toward the drinks on the table nex | V3 43-46; V3 51-54.5 | V3 @ 53.5 | yes | V3 @ 53.5 | yes |  |
| Q13 | Find a person in a blue shirt getting up from the chair behind the sna | V4 9.5-10.5 | V4 @ 9.5 | yes | V4 @ 9.5 | yes |  |
| Q14 | Show a cyclist riding across the wooden floor of the gym. | absent | V3 @ 50 | no | NOT_FOUND | yes | false match rejected |
| Q15 | Show the small freestanding sign on a slim black pole beside the pale  | V1 0-60 | V1 @ 51.5 | yes | V1 @ 51.5 | yes |  |
| Q16 | Find a bright yellow school bus driving past the parked cars. | absent | V2 @ 22 | no | V2 @ 22 | no |  |
| Q17 | Show a light-colored handbag on a black bench beside a seated person w | V1 0-60 | V1 @ 25 | yes | V1 @ 25 | yes |  |
| Q18 | Find a person in the locker-lined hallway wearing a bright yellow moto | absent | V4 @ 59.5 | no | NOT_FOUND | yes | false match rejected |
| Q19 | Show an exchange across the snack table as the customer in dark sungla | V4 51-52.5 | V4 @ 54 | no | NOT_FOUND | no | wrong moment -> NOT_FOUND |
| Q20 | Find a red bicycle parked beside the pink bench in the waiting room. | absent | V1 @ 33 | no | NOT_FOUND | yes | false match rejected |

**Correct:** baseline 15/20, cp3 15/20. **False matches** (FOUND on an absent request): baseline 4, cp3 1 (3 rejected). **Genuine matches lost:** 3.

# DataDoctor audit report: AG News

Run ag_news_asym20_seed42 · created 2026-12-10 14:36:06 · report generated 2026-12-10 14:42 UTC

Benchmark mode: ground-truth labels are known for this data.

## Dataset summary

| Measure | Value |
|---|---|
| Rows audited | 27,600 |
| Training rows | 20,000 |
| Test rows | 7,600 |
| Classes | 4 |
| Rows scored | 20,000 |

| Input |  |
|---|---|
| Input file | AG News |
| Format | ag_news |
| Input SHA-256 | 2ddcb097274d339a705286ae67b1ac12b3559f825eadd48cd2a52bcee30247d9 |

## Estimated noise and routing

| Measure | Value | Note |
|---|---|---|
| Estimated label-noise rate | 24.6% | estimate |
| Measured noise rate (ground truth) | 20.0% |  |
| LLM judgements / rows scored | 39 / 20,000 |  |
| Share of rows sent to the LLM | 0.19% | cap 2% |
| New LLM calls (cache hits) | 39 (0) |  |
| LLM tokens in / out | 19,803 / 6,608 |  |
| Virtual cost | $0.0169 | openai/gpt-oss-120b |

### Training rows per routing bucket

| Bucket | Code | Rows | Share |
|---|---|---|---|
| Auto-flagged (likely wrong) | auto_flag | 1028 | 5.1% |
| Sent to LLM judge | llm_judge | 39 | 0.2% |
| Human review queue | human_queue | 12200 | 61.0% |
| Auto-cleared | auto_clear | 6733 | 33.7% |

## Top 50 suspected label errors

The 50 scored training rows with the highest fused suspicion score, most suspicious first.

| # | Sample | Text | Given label | True label | Suggestion | Conf. | Source | Rationale |
|---|---|---|---|---|---|---|---|---|
| 1 | 1559 | 'DNA analysis' spots e-mail spam Computational biologists at IBM develop an anti-spam filter that works in the same way scientists analyse DNA. | World | World | Sci/Tech | 0.88 | Probe |  |
| 2 | 5 | The Age of Doom In 1993 six geeks had a digital nightmare that changed the culture. It's about to get far creepier | World | Business | Sci/Tech | 0.87 | Probe |  |
| 3 | 988 | Activities Slowly Resume in Florida Schools Hit Hard by Storm The Lemon Bay Manta Rays were not going to let a hurricane get in the way of football. On Friday, they headed to the practice field for the first time in eight | Business | Business | Sports | 0.83 | Probe |  |
| 4 | 1069 | Modern technology for an ancient sport One sport that relies increasingly on GPS technology is horseback riding ( quot;Space-age sport, quot; Aug. 16). Horseback riders who practice trail riding for pleasure, or the more demanding cross country sports, are beginning to use GPS i… | Business | Business | Sports | 0.51 | Probe |  |
| 5 | 7035 | Football: Liverpool v Olympiakos Liverpool coach Rafael Benitez is wary of Olympiakos duo Giovanni and Rivaldo. | World | World | Sports | 0.83 | Probe |  |
| 6 | 7145 | Industry veterans bet on open-source model A team of computer industry veterans including a former Microsoft executive are launching an open-source company that aims to be the Dell of the software industry. | World | Business | Sci/Tech | 0.76 | Probe |  |
| 7 | 11088 | Google delves deep within your computer with new desktop tool The good news? Your computer can now have a photographic memory. The bad news? Your computer can now have a photographic memory. This secretly sourced and powerfully protected photographic memory - actually | Business | Business | Sci/Tech | 0.83 | Probe |  |
| 8 | 1566 | Adrian Beltre Hits His 40th Home Run Adrian Beltre's first five full seasons in the majors were marked by stretches of inconsistency and only flashes of power potential. This year, the Los Angeles Dodgers' third baseman has become one of baseball's most prolific sluggers... | Business | World | Sports | 0.70 | Probe |  |
| 9 | 1075 | Tigers Edge Mariners in 11 Wild Innings DETROIT - Craig Monroe hit an RBI single with one out in the 11th inning, leading the Detroit Tigers to a wild 11-10 victory over the Seattle Mariners on Saturday night. The teams combined for a Comerica Park-record 36 hits, including 21 b… | World | World | Sports | 0.73 | Probe |  |
| 10 | 12412 | Taiwan AU's profit shrink sharply in third quarter amid dim outlook (AFP) AFP - AU Optronics Corp, the world's third largest flat-panel maker, said its net profit in the third quarter plunged to 4.13 billion Taiwan dollars (122.6 million US) from 14.39 billion in the second. | Sports | Sci/Tech | Business | 0.70 | Probe |  |
| 11 | 12575 | Red Sox Erase 86 Years of Futility in 4 Games The Red Sox, the team that perfected heartbreak, silenced the Cardinals, 3-0, in Game 4 to win their first World Series since 1918. | Business | World | Sports | 0.72 | Probe |  |
| 12 | 886 | NFL Game Tackles Competition Madden NFL 2005 sells more than 1.3 million copies in its first week. Also: Viacom considers buying Midway Games hellip;. China Mobile sanctions Go2joy mobile messaging unit hellip;. and more. | World | Business | Sports | 0.59 | Probe |  |
| 13 | 12021 | CTIA features new wireless devices, initiatives OCTOBER 25, 2004 (COMPUTERWORLD) - SAN FRANCISCO -- Wireless industry leaders today told 2,000 attendees at the CTIA Wireless IT and Entertainment 2004 event here that they have plenty of optimism about future growth, as two compan… | World | Business | Sci/Tech | 0.87 | Probe |  |
| 14 | 4735 | Kazmir Bests Martinez and Red Sox Scott Kazmir already is coming through with flashy wins against famous foes. The 20-year-old rookie struck out a career-high nine in his fourth major league start, leading the Tampa Bay Devil Rays over the Boston Red Sox and Pedro Martinez 5-2 T… | World | World | Sports | 0.83 | Probe |  |
| 15 | 3957 | Shakespearean text lives online The British Library is putting high-resolution copies of Shakespeare's plays on the internet. | World | World | Sci/Tech | 0.83 | Probe |  |
| 16 | 18391 | U.S. Defers Energy Leasing Near Cliff Dwellings (Reuters) Reuters - The U.S. Bureau of Land Management's\Utah state office said on Wednesday it is deferring an auction\this week of oil and natural gas leases near the Hovenweep | Sports | Sci/Tech | Business | 0.77 | Probe |  |
| 17 | 4251 | Federer Tries for Third Major Title of '04 NEW YORK - In heat or wind, before a crowd for or against him, facing Andre Agassi's baseline bashing or Tim Henman's get-to-the-net style: When Roger Federer is on his game, it doesn't seem to matter what he has to deal with. Now Lleyt… | World | World | Sports | 0.82 | Probe |  |
| 18 | 10222 | Google offering new tool Google Inc., the world #39;s most-used Internet search engine, yesterday introduced software that lets users search for files from their own computers as well as the Web, entering a new area of competition with Microsoft Corp. | Business | Business | Sci/Tech | 0.79 | Probe |  |
| 19 | 3467 | Bye-bye, floppy. It #39;s been good to know you If you #39;re a computer user, you may have several of them stacked on your desk. We #39;re talking about floppy disks - and they are pretty much becoming extinct. | Business | Business | Sci/Tech | 0.92 | Probe |  |
| 20 | 9520 | Move over iPod, for a touch of Zen Apple Computer's iPod remains the king of digital music players, but robust pretenders to the throne have begun to emerge in the Windows universe. One of them is the Zen Touch, from Creative Labs. | Business | Business | Sci/Tech | 0.79 | Probe |  |
| 21 | 9434 | Late Field Goal Keeps Jets Perfect Doug Brien kicked a 38-yard field goal with 58 seconds remaining to lift the Jets to a victory and move them to 4-0 for the second time in franchise history. | World | World | Sports | 0.78 | Probe |  |
| 22 | 8389 | Chiefs Lead Ravens in Fourth Quarter BALTIMORE - Priest Holmes had his third 100-yard rushing game of the season and the Kansas City Chiefs held a 20-17 lead over the Baltimore Ravens after three quarters Monday night. Trent Green led the Chiefs 60 yards in 11 plays on the tiebr… | Business | World | Sports | 0.72 | Probe |  |
| 23 | 10225 | Google search program gets jump on Microsoft Internet search leader Google Inc. yesterday introduced Google Desktop Search, a free program that creates an index of the files on a user #39;s own computer. | World | Business | Sci/Tech | 0.75 | Probe |  |
| 24 | 16360 | Music Industry Is Trying Out New Releases as Digital Only Universal has signed a handful of artists to a digital-only record label. Starting Tuesday, it will release songs through online services like iTunes. | World | World | Sci/Tech | 0.76 | Probe |  |
| 25 | 4801 | NHL to Lock Out Players Thursday NEW YORK - The NHL will lock out its players Thursday, starting a work stoppage that threatens to keep the sport off the ice for the entire 2004-05 season. The long-expected decision was confirmed by NHL owners Wednesday following a meeting in Ne… | World | World | Sports | 0.82 | Probe |  |
| 26 | 7942 | Ichiro Breaks Sisler's Season Hits Record SEATTLE - The 258th hit in 2004 for Ichiro Suzuki was like so many others, a little ground ball up the middle. Only this one made history - a hit cheered 'round the world... | World | World | Sports | 0.77 | Probe |  |
| 27 | 3666 | Space Capsule Crashes in Utah The Genesis space capsule, which promised scientists potential clues to the origin of the solar system, crashed to Earth today. | World | World | Sci/Tech | 0.89 | Probe |  |
| 28 | 139 | Microsoft takes down SP2 swappers Microsoft is stopping people getting hold of a key security update via net-based file- sharing systems. | Business | Business | Sci/Tech | 0.85 | Probe |  |
| 29 | 5671 | Football: Man Utd beat Liverpool Mikael Silvestre's headed brace gives Man Utd victory over Liverpool on Rio Ferdinand's return to first-team action. | Business | World | Sports | 0.74 | Probe |  |
| 30 | 1480 | Solidarity sit-ins held in West Bank People in many West Bank cities and towns have staged a general sit-in to express solidarity with fellow Palestinians held in Israeli jails, Aljazeera #39;s correspondent reports. | Sports | Sci/Tech | World | 0.63 | Probe |  |
| 31 | 2284 | Quest for holy grail of game controllers The quest for a wireless, robust video game controller is a hit and miss task. | Business | World | Sci/Tech | 0.67 | Probe |  |
| 32 | 9874 | Reseller Selling Standalone Windows Media Center Software At least one vendor is selling OEM copies of Microsoft #39;s new Windows XP Media Center Edition 2005 operating system online, possibly exploiting a loophole in Microsoft #39;s contracts. | World | Business | Sci/Tech | 0.82 | Probe |  |
| 33 | 1175 | Post-9/11 Mergers Brought Problems Government service firms often leaped before they looked as they scrambled to buy their way into the booming intelligence and anti-terrorism field.&lt;br&gt;&lt;FONT face="verdana,MS Sans Serif,arial,helvetica" size="-2" color="#666666"&gt;&lt;… | Sports | Sci/Tech | Business | 0.57 | Probe |  |
| 34 | 10346 | Google Desktop privacy branded #39;unacceptable #39; Google #39;s Desktop represents a privacy disaster just waiting to happen, a rival has warned. David Burns, Copernic CEO, says users should know that the giant ad broker intends to mix public and private queries | World | Business | Sci/Tech | 0.79 | Probe |  |
| 35 | 1376 | Bonderman Ks 14 As Tigers Maul White Sox DETROIT - Jeremy Bonderman struck out a career-high 14 and scattered eight hits in his first career shutout, leading the Detroit Tigers to a 7-0 victory over the slumping Chicago White Sox on Monday night. Bonderman (7-10) threw his first… | Business | World | Sports | 0.76 | Probe |  |
| 36 | 10649 | Google Ogles Your Hard Drive The company's Desktop Search utility is an impressive way to find information on your computer. | Business | Business | Sci/Tech | 0.87 | Probe |  |
| 37 | 15596 | Vivendi Ups Forecast After Strong Quarter (Reuters) Reuters - France's largest media company, Vivendi\Universal, raised its 2004 earnings forecast as it reported a\19 percent increase in third-quarter underlying operating\profit, buoyed by a rebound in music and strong mobile ph… | Sports | Sci/Tech | Business | 0.77 | Probe |  |
| 38 | 10350 | Rain in Boston Postpones BoSox-Yanks Game BOSTON - Steady rain Friday night forced major league baseball to postpone Game 3 of the AL championship series between the Boston Red Sox and New York Yankees. The steady rain began about two hours before the scheduled 8:19 p.m... | World | World | Sports | 0.77 | Probe |  |
| 39 | 4383 | Bucs' Galloway Will Miss Four to Six Weeks TAMPA, Fla. - Tampa Bay's sputtering offense suffered a major blow Monday when the team learned receiver Joey Galloway will miss four to six weeks after aggravating a groin injury... | World | World | Sports | 0.78 | Probe |  |
| 40 | 8912 | Nintendo Says 12 DS Games to Debut in Japan Japan #39;s Nintendo Co. Ltd. said on Thursday it will make available 12 software titles for its new quot;DS quot; handheld game console when the dual-screen machine debuts in Japan on Dec. 2. | World | Business | Sci/Tech | 0.65 | Probe |  |
| 41 | 4501 | Sosa Homers As Cubs Club Pirates 7-2 CHICAGO - Sammy Sosa homered for the first time in more than two weeks and Derrek Lee drove in three runs to lead the Chicago Cubs to a 7-2 victory over the Pittsburgh Pirates on Monday night. Moises Alou and Neifi Perez also homered for the… | World | World | Sports | 0.83 | Probe |  |
| 42 | 3365 | Tennis: Henman win in US Open Tim Henman reaches the US Open quarter-finals for the first time after Nicolas Kiefer retires injured. | Business | World | Sports | 0.81 | Probe |  |
| 43 | 9626 | Canas Wins on Opening Day at CA Trophy Sixth-seeded Guillermo Canas of Argentina beat wild card Julian Knowle of Austria 6-2, 6-4 Monday on the first day of the CA Trophy. | Business | World | Sports | 0.73 | Probe |  |
| 44 | 10693 | Google Desktop Search Doesn #39;t Threaten Security Opinion: Privacy hysterics bring old whine in new bottles to the Internet party. The desktop search beta from this Web search leader doesn #39;t do anything you can #39;t do already. | Business | Business | Sci/Tech | 0.88 | Probe |  |
| 45 | 7135 | Microsoft #39;s European Catch-22 It #39;s a real pity that the classic American sitcom Diff #39;rent Strokes never got broadcast in Luxembourg. If it had, I could almost see the judges at Microsoft #39;s antitrust hearing | World | Business | Sci/Tech | 0.52 | Probe |  |
| 46 | 10489 | BoSox, Astros Play for Crucial Game 4 Wins The Boston Red Sox entered this AL championship series hoping to finally overcome their bitter rivals from New York following a heartbreaking seven-game defeat last October. Instead, they've been reduced to trying to prevent the Yankees… | World | World | Sports | 0.78 | Probe |  |
| 47 | 5582 | Ready for Windows Service Pack 2? Nothing elicits fear and loathing across the land like the announcement of a major Windows upgrade. Grown men and women quake at the thought of hours of troubleshooting. Corporate IT departments don full battle gear and issue stern warnings agai… | Business | Business | Sci/Tech | 0.85 | Probe |  |
| 48 | 5722 | Twins Clinch Third Straight Division Title CHICAGO - If the Minnesota Twins couldn't win the AL Central title at home, Chicago was the next-best place for a party. Torii Hunter and Corey Koskie each hit a two-run homer in the first inning, and the Twins clinched their third stra… | World | World | Sports | 0.81 | Probe |  |
| 49 | 5280 | Barry Bonds Hits 700th Career Home Run SAN FRANCISCO - Barry Bonds hit his 700th home run Friday night, toppling another milestone and edging closer to Babe Ruth and Hank Aaron in his quest to become the greatest slugger in baseball history. Bonds rewarded his fans in the opener… | World | World | Sports | 0.78 | Probe |  |
| 50 | 451 | Home users get Windows update Microsoft is making its important security update for Windows XP available on auto-update servers today. | World | World | Sci/Tech | 0.77 | Probe |  |

## Data hygiene

| Finding | Code | Pairs |
|---|---|---|
| Exact duplicates | exact_dup | 2 |
| Near-duplicates | near_dup | 260 |
| Train/test leakage | cross_split_leak | 93 |
| Label conflicts (duplicates with different labels) | label_conflict | 84 |

### Examples

First 25 of 439 findings; all are in hygiene.csv.

| Finding | Sample i | Sample j | Splits | Labels | Similarity | Text i | Text j |
|---|---|---|---|---|---|---|---|
| Exact duplicates | 13107 | 24904 | train / test | Sci/Tech / Sci/Tech | 1.000 | China Closes 1,600 Internet Cafes In Crackdown China shut 1,600 Internet cafes between February and August and imposed \$12.1 million worth… | China Closes 1,600 Internet Cafes in Crackdown China shut 1,600 Internet cafes between February and August and imposed \$12.1 million worth… |
| Exact duplicates | 13366 | 24988 | train / test | Sci/Tech / Sci/Tech | 1.000 | Germans Use Nokia Phones In Wireless Ticket Trial The world #39;s top mobile phone maker Nokia said on Tuesday its phones would be used in… | Germans Use Nokia Phones in Wireless Ticket Trial The world #39;s top mobile phone maker Nokia said on Tuesday its phones would be used in… |
| Near-duplicates | 79 | 20880 | train / test | Sports / Sci/Tech | 0.980 | Infocus: Deploying Network Access Quarantine Control, Part 1 This article discusses Network Access Quarantine Control with Windows Server 2… | Infocus: Deploying Network Access Quarantine Control, Part 2 This article discusses Network Access Quarantine Control in Windows Server 200… |
| Near-duplicates | 126 | 128 | train / train | World / World | 0.982 | Israel Turns Up Heat on Palestinian Hunger Strike (Reuters) Reuters - Israel declared psychological war on\hunger-striking Palestinian pris… | Israel Turns Up Heat on Palestinian Hunger Strike JERUSALEM (Reuters) - Israel declared psychological war on hunger-striking Palestinian pr… |
| Near-duplicates | 141 | 153 | train / train | World / Business | 0.997 | Ex-Chess Champion Fischer to Marry Japanese Woman TOKYO (Reuters) - In a bold gambit worthy of the chess champion he once was, Bobby Fische… | Ex-Chess Champion Fischer to Marry Japanese Woman TOKYO (Reuters) - In a bold gambit worthy of the chess champion he once was, Bobby Fische… |
| Near-duplicates | 150 | 20070 | train / test | Sci/Tech / Sci/Tech | 0.980 | China's Red Flag Linux to focus on enterprise The company behind China's leading Linux client distribution, Red Flag Software Co. Ltd., is… | China's Red Flag Linux to focus on enterprise Red Flag Software Co., the company behind China's leading Linux client distribution, plans to… |
| Near-duplicates | 185 | 219 | train / train | World / World | 0.982 | Thorpedo Sinks Phelps' Shot at Record ATHENS, Greece - The kid couldn't catch the Thorpedo - and he won't be catching Mark Spitz, either. M… | Thorpedo Sinks Phelps' Shot at Spitz Mark ATHENS, Greece - The kid couldn't catch the Thorpedo - and he won't be catching Mark Spitz, eithe… |
| Near-duplicates | 189 | 198 | train / train | World / Business | 0.999 | Congolese Massacre Victims in Burundi Mourned GATUMBA, Burundi (Reuters) - Mourners covered their faces to block the smell of disinfectant… | Congolese Massacre Victims in Burundi Mourned GATUMBA, Burundi (Reuters) - Mourners covered their faces to block the smell of disinfectant… |
| Near-duplicates | 212 | 214 | train / train | Sports / World | 0.997 | New bird spotted in Philippines A bird species new to science has been found by researchers on a remote island in the northern Philippines. | New bird spotted in Philippines A bird species new to science is found by researchers on a remote island in the Philippines. |
| Near-duplicates | 246 | 20097 | train / test | Business / Business | 0.984 | Staples Profit Up Sharply, to Enter China NEW YORK (Reuters) - Staples Inc. &lt;A HREF="http://www.investor.reuters.com/FullQuote.aspx?tick… | Staples Profit Up, to Enter China Market NEW YORK (Reuters) - Staples Inc. &lt;A HREF="http://www.investor.reuters.com/FullQuote.aspx?ticke… |
| Near-duplicates | 307 | 20105 | train / test | Sports / Sports | 0.977 | Edwards banned from Games ATHENS (Reuters) - World 100 metres champion Torri Edwards will miss the Athens Olympics after her appeal against… | Edwards Banned from Games - Source ATHENS (Reuters) - World 100 meters champion Torri Edwards will miss the Athens Olympics after her appea… |
| Near-duplicates | 336 | 349 | train / train | Sports / Sports | 0.966 | Windows XP Security Update Delayed Microsoft Corp. has delayed automated distribution of a major security upgrade to its Windows XP operati… | XP security update delayed MICROSOFT has delayed automated distribution of a major security upgrade to its Windows XP Professional operatin… |
| Near-duplicates | 343 | 346 | train / train | Business / Business | 0.969 | Borders Profits Rise, Raises Outlook NEW YORK (Reuters) - Borders Group Inc. &lt;A HREF="http://www.investor.reuters.com/FullQuote.aspx?tic… | Borders Profits Up, Outlook Raised NEW YORK (Reuters) - Borders Group Inc. &lt;A HREF="http://www.investor.reuters.com/FullQuote.aspx?ticke… |
| Near-duplicates | 414 | 417 | train / train | World / Business | 0.965 | Bank of America Plans Big Layoffs -Paper (Reuters) Reuters - Bank of America Corp. (BAC.N), plans\on Wednesday to lay off hundreds of telle… | Bank of America Plans Big Layoffs -Paper NEW YORK (Reuters) - Bank of America Corp. (BAC.N: Quote, Profile, Research) , plans on Wednesday… |
| Near-duplicates | 434 | 435 | train / train | Business / Business | 0.974 | Mortgage Applications Jump in Aug 13 Week (Reuters) Reuters - New applications for U.S. home loans\rose last week while refinancings surged… | Mortgage Applications Jump in Aug 13 Week NEW YORK (Reuters) - New applications for U.S. home loans rose last week while refinancings surge… |
| Near-duplicates | 492 | 26904 | train / test | Sci/Tech / Sci/Tech | 0.974 | Experts Push for More Computer Security Efforts Computer-security experts, including former government officials, urged the Bush administra… | Experts Push for More Computer Security Efforts WASHINGTON (Reuters) - Computer-security experts, including former government officials, ur… |
| Near-duplicates | 496 | 18168 | train / train | Business / Sports | 0.976 | Intel Says It's Recovered from Missteps SAN FRANCISCO (Reuters) - Intel Corp. &lt;A HREF="http://www.investor.reuters.com/FullQuote.aspx?ti… | Intel Says It's 'Recovered' from Costly Missteps SAN FRANCISCO (Reuters) - Intel Corp. &lt;A HREF="http://www.reuters.co.uk/financeQuoteLoo… |
| Near-duplicates | 503 | 20184 | train / test | Business / Business | 0.992 | Airlines to Cut Flights at Chicago O'Hare WASHINGTON (Reuters) - U.S. airlines have agreed to limit flights into Chicago's O'Hare Internati… | Airlines Agree to Cut Flights at Chicago O'Hare CHICAGO (Reuters) - U.S. airlines have agreed to limit flights into Chicago's O'Hare Intern… |
| Near-duplicates | 570 | 20205 | train / test | Sports / Sports | 0.978 | Crowd Inspires Greek Beach Volleyballers; US Duo Ousted ATHENS (Reuters) - A roaring crowd helped inspire Greece #39;s top women #39;s beac… | Crowd Inspires Greek Beach Volleyballers; U.S. Duo Ousted ATHENS (Reuters) - A roaring crowd helped inspire Greece's top women's beach voll… |
| Near-duplicates | 572 | 581 | train / train | Sci/Tech / Sci/Tech | 0.979 | Ford Drops Oracle-based Purchasing System Ford Motor Co. on Wednesday said it has scrapped a 5-year-old project to move suppliers over to a… | Ford Drops Oracle-based Purchasing System Ford Motor Co. on Wednesday said it has scrapped a five-year-old project to move suppliers over t… |
| Near-duplicates | 676 | 705 | train / train | Business / World | 0.988 | UK Police Arrest One Man Under Anti-Terror Laws (Reuters) Reuters - Police arrested a man in central England\on Thursday under anti-terrori… | UK Police Arrest One Man Under Anti-Terror Laws LONDON (Reuters) - Police arrested a man in central England on Thursday under anti-terroris… |
| Near-duplicates | 687 | 20257 | train / test | Sports / Sci/Tech | 0.990 | Drugstore Offers New Wave of Disposable Cameras (Reuters) Reuters - Pharmacy chain CVS Corp. on Thursday\said it would offer the world's fi… | Drugstore Offers New Wave of Disposable Cameras NEW YORK (Reuters) - Pharmacy chain CVS Corp. on Thursday said it would offer the world's f… |
| Near-duplicates | 716 | 718 | train / train | World / World | 0.967 | Israel AG Says Shift Barrier to Avoid Sanctions (Reuters) Reuters - Israel's attorney general urged the\government Thursday to swiftly rero… | Israel AG Says Shift Barrier to Avoid Sanctions JERUSALEM (Reuters) - Israel's attorney general urged the government Thursday to swiftly re… |
| Near-duplicates | 843 | 20296 | train / test | World / World | 0.979 | 30,000 More Sudanese Threaten to Cross to Chad - UN GENEVA (Reuters) - Some 30,000 Sudanese, victims of fresh attacks by Arab militia insid… | 30,000 More Sudanese Threaten to Cross to Chad -UN (Reuters) Reuters - Some 30,000 Sudanese, victims of fresh\attacks by Arab militia insid… |
| Near-duplicates | 860 | 862 | train / train | Business / Business | 0.967 | Treasuries Yields Near Recent Lows NEW YORK (Reuters) - Yields on U.S. Treasuries held near recent lows on Friday as oil topped \$49 a barr… | Treasuries Yields Near Recent Lows (Reuters) Reuters - Yields on U.S. Treasuries held near\recent lows on Friday as oil topped #36;49 a bar… |

## Review progress

| Measure | Value |
|---|---|
| Decisions recorded (all history) | 0 |
| Samples with a decision | 0 |
| Flagged rows reviewed | 0 of 13,267 |

No corrected dataset has been exported yet.

## Output files

In the run's `exports/` folder.

| File | Size |
|---|---|
| report.html |  |
| report.md |  |

### Settings used

| Setting | Value |
|---|---|
| Mode | benchmark |
| Backbones (A / B) | minilm_l6 / bge_small |
| Profile | english |
| Router | pairwise_v1v2 |
| LLM budget cap | 2% of scored rows |
| LLM provider (requested / used) | groq / groq |
| k-NN k | 15 |
| RRF kappa | 60 |
| OOF folds | 5 |
| Map projection | umap |
| Seed | 42 |
| Column mapping | {} |
| Version: datadoctor | 2.1.0 |
| Version: python | 3.11.9 |
| Version: numpy | 2.4.6 |
| Version: pandas | 3.1.2 |
| Version: scikit-learn | 1.9.1 |
| Version: torch | 2.15.0+cpu |
| Version: transformers | 5.24.1 |

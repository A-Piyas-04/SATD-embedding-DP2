"""Text of The_Story_So_Far.pdf. Every P(...) is exactly one page; 08_story.py checks that."""
import re
B = open("scripts/story/body.html", encoding="utf-8").read()   # first version: cover text is reused
PAGES = [re.search(r'<section class="cover">.*?</section>', B, re.S)[0]]
TOC = []


def P(num, title, stand, html, id=None, icons="", sub=False):
    if id: TOC.append((id, num, title, icons, len(PAGES) + 1))
    # heading emoji: the key things on this page, taken from its cards; pages without cards use `icons`
    tags = list(dict.fromkeys(re.findall(r'<h3><i>(.+?)</i>|<dt><span class="e">(.+?)</span>', html)))
    tags = " ".join(dict.fromkeys(a or b for a, b in tags)) or icons
    tags = f'<i class="tags">{tags}</i>' if num and tags else ""
    head = f'<div class="ch{" sub" if sub else ""}"><b>{num}</b><div><h2>{title}</h2>{f"<p>{stand}</p>" if stand else ""}</div>{tags}</div>'
    PAGES.append(f'<section class="page"{f" id=c{id}" if id else ""}>{head}{html}</section>')


def K(icon, label, title, *rows):
    return f'<div class="key"><h3><i>{icon}</i><b>{label}</b><span>{title}</span></h3><dl>' + "".join(f"<dt>{a}</dt><dd>{b}</dd>" for a, b in rows) + "</dl></div>"


P("", "The whole story in one minute", "", '''
<div class="wide" style="max-width:158mm">
<p class="lead">You had built models that find technical debt in comments written by <span class="hu">people</span>. Then you asked a new question: what about code written by <span class="ai">AI</span>?</p>
<p class="lead">You sent me a paper that had started on this. I checked it, found its main result depends on how you count, and went back to the larger public data behind it. From that I built our own dataset of 84,418 commits.</p>
<p class="lead">My first count said AI agents admit <b>less</b> debt than people. Then I looked at how agents actually talk. About half the time they don’t write “TODO” at all. They write “for now” or “in a real implementation”. Once I counted those too, the picture turned over. <mark>Overall, we can’t say AI admits more or less debt than people do. AI just words it differently, so the usual tool misses about half of it.</mark></p>
<p class="lead">On the way I also found a problem in the training data we all used, which means your earlier scores need to be run again.</p>
</div><ul class="toc wide">{{toc}}</ul>''')

P("", "Everything I did, on one page", "These labels come back in the headings, so you can always spot the key things.", '''
<table class="wide"><tr><th style="width:43mm">Look for this label</th><th>What it covers in this project</th><th style="width:14mm;text-align:right">Page</th></tr>
<tr><td class="lab"><span class="e">📦</span> DATASET</td><td>Three public datasets. <b>1.</b> The paper’s own files. <b>2.</b> AIDev, the big one we mined. <b>3.</b> The Sutoyo training data, which you already used.</td><td style="text-align:right">{{p:ds1}}, {{p:ds2}}, {{p:ds3}}</td></tr>
<tr><td class="lab"><span class="e">🧹</span> DATA CLEANING</td><td>From 220,883 commit entries down to 84,418 commits we can trust.</td><td style="text-align:right">{{p:clean}}</td></tr>
<tr><td class="lab"><span class="e">🧬</span> AUGMENTATION</td><td>I added none. The Sutoyo files already contained machine-made copies, and that turned out to be a problem.</td><td style="text-align:right">{{p:aug}}</td></tr>
<tr><td class="lab"><span class="e">🧮</span> STATISTICS</td><td>Six measures that link AI-written code and SATD. This is counting and comparing, not model training.</td><td style="text-align:right">{{p:stat}}, {{p:six}}</td></tr>
<tr><td class="lab"><span class="e">🤖</span> MODEL TRAINING</td><td>Three small runs with simple, word-based models. <b>1.</b> Is the training data leaking? <b>2.</b> Can a model trained on people find AI’s debt? <b>3.</b> Can a model tell AI from human?</td><td style="text-align:right">{{p:tr1}}, {{p:tr2}}, {{p:tr3}}</td></tr>
<tr><td class="lab"><span class="e">💻</span> <span class="e">🌐</span> WHERE IT RAN</td><td>Mining and statistics: your PC, once, after you agreed. All model training: Claude’s cloud, never your PC.</td><td style="text-align:right">{{p:out}}, {{p:tr1}}</td></tr>
<tr><td class="lab"><span class="e">📊</span> OUTPUT</td><td>The scores and results each step produced.</td><td style="text-align:right">{{p:tr1}}, {{p:tr2}}, {{p:tr3}}</td></tr>
<tr><td class="lab"><span class="e">📁</span> FILES</td><td>Parquet, CSV, Excel, JSON and notebook files, with where each one is.</td><td style="text-align:right">{{p:out}}, {{p:files}}</td></tr></table>
<div class="key"><h3><i>⚠️</i><b>NOT DONE YET</b><span>So nobody gets the wrong idea</span></h3><dl>
<dt>Your big models</dt><dd>I did <b>not</b> train or re-train Qwen3, E5, BGE-M3 or CodeBERT. A Kaggle notebook for Qwen3 and CodeBERT is written, but it has never been run.</dd>
<dt>Model files</dt><dd>There are <b>no new model files</b>. My three small training runs gave back scores only.</dd>
<dt>Human labels</dt><dd>The sample of 150 comments was judged by me, an AI. Two of you need to judge it again.</dd></dl></div>''')

P("1", "Two comments", "Everything in this project comes down to the difference between them.", '''
<p class="lead">Read these two comments. Both are real, and both sit in public projects on GitHub.</p>
<div class="spec wide">
<div>// <mark>Hack</mark> to make api call as a server and not client, should probably create a new (internal) function for this<small>Written by a person, in stack-auth</small></div>
<div>// <mark>Placeholder implementation</mark> - <mark>would use actual</mark> Daytona API<small>Written by an AI agent (Cursor), in mastra</small></div>
</div>
<aside><b>Technical debt</b>A shortcut in code that works today but will cost someone time later.</aside>
<p>They are saying the same thing: <i>this works, but it isn’t done properly.</i> The first one says it in a word every developer knows, “hack”. The second one is more polite. It never says hack, TODO or FIXME.</p>
<aside><b>SATD</b>Self-admitted technical debt. The same shortcut, but the author has written a comment admitting it.</aside>
<p>Now imagine you are searching a million lines of code for debt. You would search for the famous words. You would find the first comment. You would walk straight past the second.</p>
<h3>Two names to remember</h3>
<p>To keep the two apart, I gave them names. They are ours, for this project, and the whole story turns on them.</p>
<table class="wide"><tr><th style="width:38mm">Name</th><th>What it means</th><th style="width:66mm">Words that give it away</th></tr>
<tr><td>Explicit SATD</td><td>The debt is admitted with one of the famous marker words</td><td>TODO, FIXME, XXX, hack, workaround</td></tr>
<tr><td>Implicit SATD</td><td>The same admission, without any of those words</td><td>“for now”, “placeholder”, “simplified version”, “in a real implementation”</td></tr></table>
<h3>One more word: agent</h3>
<p>An <b>agent</b> is an AI tool that writes and submits code by itself. In our data these are Copilot, Devin, Cursor, Claude Code and Jules. When I say “AI” in this document, I mean them.</p>''', "1")

P("2", "Where you already were", "Your models worked well, on text written by people.", '''
<aside><b>Embedding</b>A way to turn a sentence into a list of numbers, so that sentences with similar meaning get similar numbers.</aside>
<p>Before I joined, your team had already done a full study. You took comments, issues, commit messages and pull requests, and trained models to answer two questions: <i>is this SATD?</i> and <i>which type is it?</i></p>
''' + K("🤖", "MODEL TRAINING", "What you had already trained, before me",
  ("Embeddings", "Qwen3, E5 and BGE-M3, used as they are, without fine-tuning"),
  ("Classifiers", "XGBoost and logistic regression on top. XGBoost won every time"),
  ("Pipeline A data", "31 sources merged, then balanced with T5 paraphrases"),
  ("Pipeline B data", "The four files published by Sutoyo and colleagues"),
  ("Model files", "32 <code>.joblib</code> files from Pipeline A, in your Google Drive"),
  ("Used on", "458,232 new GitHub issues, saved as <code>satd_classification_results.parquet</code>"),
  ("What I changed", "Nothing. All of this is exactly as you left it")) + '''
<aside><b>Macro F1</b>A score from 0 to 1 that treats every class as equally important, even rare ones. Higher is better.</aside>
<p>On Pipeline B the “which type” results looked excellent. For pull requests you reached a macro F1 of 0.964, against 0.876 for the BERT baseline.</p>
<p>Remember that number. We will come back to it in chapter 9, and it will be a little uncomfortable.</p>
<p>But first, notice what is missing. All of that work is about debt admitted by <i>people</i>. More and more code is now written by agents. Does an agent admit its shortcuts at all? Does it do so in the same way?</p>
<p><mark>That was the new question.</mark></p>''', "2", "🤖")

P("3", "The paper you sent me", "You asked: can we use it, and can we use its data?", '''
<aside><b>The paper</b>Brahmi, Ouni, Sayagh and Saied, MSR 2026. MSR is a research conference about mining software repositories.</aside>
<p>The short answer is yes. The paper studies 525 debt comments written by AI agents, and the authors put their files online. No scraping needed.</p>
<p>Its headline is that <span class="hu">humans</span> write more SATD than <span class="ai">AI agents</span>. I could have copied that sentence and moved on. Instead I opened their files and did the sums again, and something odd happened.</p>
<figure class="wide"><b>Same paper, same comments. Only the thing we divide by changes.</b>{{denom}}<figcaption>Calculated from the paper’s own totals: 820 AI and 1,991 human SATD comments.</figcaption></figure>
<p>Divide by commits, and humans have more. Divide by comments, and humans still have more. Divide by files, and suddenly AI has more.</p>
<p>Nobody made a mistake in the arithmetic. In this data a human commit touches about 11 files and an AI commit about 4 or 5. So the choice of “per what?” quietly decides who wins.</p>
<p class="big">Same data, opposite answers. So which one do you believe?</p>
<p>That question bothered me enough to look deeper into their files. The next page shows what I found.</p>''', "3", "📦")

P("3", "What was inside the paper’s files", "", K("📦", "DATASET 1", "The paper’s own files",
  ("What it contains", "576 AI and 1,693 human debt comments. 525 of the AI ones also have a topic, labelled by hand"),
  ("Also inside", "A tracking file that follows 478 AI comments to see if they were fixed"),
  ("Format and size", "Excel files, 3 MB, free on figshare and GitHub"),
  ("Licence", "None stated. Ask the authors before sharing it further"),
  ("What we use it for", "Checking the paper (this chapter) and testing our detector (chapter 10)"),
  ("Where it is", "<code>external/figshare_brahmi_msr26/</code>")) + '''
<aside><b>Merge commit</b>A commit that joins two branches. It brings in work that was already written earlier, often by someone else.</aside>
<p>Two more things caught my eye:</p>
<ul><li><b>Merge commits.</b> The paper doesn’t say whether it removed them. They matter a lot, as the next chapter will show.</li>
<li><b>How fast debt gets fixed.</b> In their tracking file, 8 fixes are dated <i>before</i> the debt appeared. One single commit accounts for 45 of the 233 dated fixes.</li></ul>
<h3>So is it a bad paper?</h3>
<p>No. It opened the topic, and I could check it only because the authors shared everything. The data is still useful to us as a test set.</p>
<p>But it told me what to do next. <mark>If the answer depends on how you count, we should do our own counting.</mark></p>''', sub=True)
MARK = {"ds1": len(PAGES)}

P("4", "Building our own dataset", "The counting is easy. Knowing who wrote the code is hard.", '''
<aside><b>Pull request</b>A bundle of commits that someone proposes to add to a project. Others review it, then merge it or reject it.</aside>
<p>The paper took its data from a bigger public collection called AIDev, which gathers pull requests opened by AI agents. It is free, so I went straight to the source.</p>
''' + K("📦", "DATASET 2", "AIDev, version 4. This is our main data",
  ("What it contains", "Pull requests, commits and the changed code of every commit, up to October 2025"),
  ("Where it is from", "Hugging Face, <code>hao-li/AIDev</code>. Licence CC BY 4.0, so we may use and share it with credit"),
  ("Format and size", "5 Parquet files, 1.4 GB. The biggest has 1.8 million rows, one for each changed file"),
  ("What I took from it", "Every comment on a newly added line of code"),
  ("Where it is", "<code>data/raw/aidev_v4/</code>. You can delete it, the script downloads it again")) + '''
<p>Then three problems showed up, one after another.</p>
<h3>Problem one: who actually wrote this commit?</h3>
<p>Copilot, Devin and Jules commit from their own accounts. That is easy: agent account means AI, person’s account means human. But Codex commits under the <i>developer’s</i> name. From outside, you cannot tell which of the two typed the code.</p>
<p>I could have guessed. I chose not to, and set aside every commit where the author was unclear. That cost us 50,155 commits. It hurts, but <mark>a wrong label is worse than a missing one.</mark></p>''', "4", "📦 🧹 📁")
MARK["ds2"] = len(PAGES)

P("4", "Cleaning it", "", '''
<h3 style="margin-top:0">Problem two: merge commits make people look guilty</h3>
<p>When a person merges a branch, the commit can carry thousands of lines they never wrote, including other people’s old TODOs. In this data 25% of human commits were merges, against 0.5% of AI commits. Leave them in, and humans get blamed for debt that isn’t theirs. So all merges went out.</p>
<h3>Problem three: code that nobody really wrote</h3>
<p>Some files are copied libraries or are produced by a tool. Some comments are only moved from one place to another. None of that is new debt, so I removed it as well.</p>
''' + K("🧹", "DATA CLEANING", "Everything I removed",
  ("Unclear authors", "50,155 commits where we can’t tell AI from human, plus 1,200 by bots or with no name"),
  ("Merge commits", "All of them"),
  ("Not hand-written", "Copied libraries, generated files, lock files, and anything that isn’t code"),
  ("Extreme sizes", "Commits that add no lines, and 57 giant ones that add more than 10,000"),
  ("Moved comments", "About 1 in 10 debt comments was only moved, not new"),
  ("Repeats", "In the final spreadsheet, a repeated comment appears once per project")) + '''
<figure class="wide"><b>What was left after each step</b>{{funnel}}</figure>''', sub=True)
MARK["clean"] = len(PAGES)

P("4", "What came out", "", '''
<aside><b>Parquet</b>A table file, like CSV but much smaller and faster. Excel can’t open it directly. In Python: <code>pd.read_parquet(...)</code></aside>
<p>We ended with <span class="ai">69,483 AI commits</span> and <span class="hu">14,935 human commits</span> from 4,236 projects. Inside them were 5,715 different debt comments. One row looks like this:</p>
<table class="wide"><tr><th>author_type</th><th>agent</th><th>kind</th><th style="width:74mm">text</th><th>repo</th></tr>
<tr><td>ai</td><td>Claude</td><td>implicit</td><td><code>For now, just stub implementations to get the build working</code></td><td>facebook/idb</td></tr>
<tr><td>human</td><td></td><td>explicit</td><td><code>TODO use cookie instead of simpleDb</code></td><td>OneKeyHQ/app-monorepo</td></tr></table>
''' + K("📁", "OUTPUT FILES", "What the mining produced, in data/processed/",
  ("satd_ai_vs_human.csv", "<b>The one you want.</b> 5,715 debt comments with author, agent, project and links. Opens in Excel"),
  ("commits.parquet", "140,888 rows, one per commit: author type, size, language, number of debt comments"),
  ("satd.parquet", "15,567 rows, one for every comment that matched any word list, before the final cleaning"),
  ("deleted.parquet", "8,719 rows: debt comments that were deleted. Used to see what gets fixed (chapter 8)"),
  ("pr_order.parquet", "220,883 rows: the order of commits inside each pull request")).replace('<dl>', '<dl style="grid-template-columns:46mm 1fr">') + '''
''' + K("💻", "WHERE IT RAN", "On your PC, one time",
  ("Why there", "The cloud machine is blocked from Hugging Face, so it could not download AIDev. I asked, and you said “My PC, this once”"),
  ("What it did", "Reading and counting only. No model training"),
  ("Script", "<code>scripts/01_mine_aidev.py</code>, about 3 minutes once the data is downloaded")), sub=True)
MARK["out"] = len(PAGES)

P("5", "The first answer, and why I didn’t stop there", "The obvious count gave an obvious answer. It was only half of it.", '''
<p>I started with the famous words: TODO, FIXME, hack and so on. Out of every 1,000 commits, about 28 human ones added explicit debt, against about 19 AI ones.</p>
<p>So AI agents are cleaner? It would have been easy to stop there. It even agrees with the paper.</p>
<p>But think about who these words are for. This is my guess, not a finding: a developer writes TODO as a note to themselves or a teammate. An agent has no tomorrow and no teammate. It is explaining itself to whoever asked for the code. So when it cuts a corner, it tends to describe the corner politely:</p>
<div class="spec wide">
<div>// <mark>For now</mark>, just stub implementations to get the build working<small>Claude, in facebook/idb</small></div>
<div>// <mark>Simplified implementation</mark> - would normally use database/downloader APIs<small>Copilot, in PeerBanHelper</small></div>
<div>// <mark>In production, this</mark> would check if the expected result occurred<small>Copilot, in artipub</small></div>
</div>
<p>Read the last one again. It is a check that does not check. That is real debt, and not one of the famous words is in it.</p>
<p class="big">So I wrote a second list, for phrases like these, and counted again.</p>''', "5", "📊")

P("5", "The second count", "", '''
<figure class="wide" style="margin-top:0"><b>Out of every 1,000 commits, how many add debt?</b>{{flip}}<figcaption>Simple counts, before any correction. “Implicit” means the comment has none of the famous words.</figcaption></figure>
<p class="big">With the famous words, humans lead. With the quiet words, AI leads by more than three to one.</p>
<p>This is the most important picture in the document. If you remember one thing, remember that the lead changes sides.</p>
<h3>But agents are not all alike</h3>
<p>“AI” here is an average over five very different tools. Look at how far apart they are:</p>
<figure class="wide"><b>Implicit debt: commits out of every 1,000 that add it</b>{{agents}}<figcaption>Simple counts. Jules has only 585 commits, so its number is less certain than the others.</figcaption></figure>
<p>Claude is at the top and Devin is almost at zero, below even the human line. I don’t know why yet. So when you say “AI does this”, remember that it depends on which AI.</p>''', icons="📊", sub=True)

P("6", "“But what if…?”", "A surprising result is exactly when you should doubt yourself. So I tried to break it.", '''
<p>For each doubt I ran the comparison again in a stricter way. To follow the results you need one tool, the <b>odds ratio</b>. It is simpler than it sounds:</p>
<figure class="wide" style="margin:3mm 0 4mm">{{ruler}}</figure>
''' + K("🧮", "STATISTICS", "How the checks were done",
  ("Data", "The 84,418 cleaned commits from chapter 4"),
  ("Method", "Odds ratios and logistic regression. No machine learning model is trained here"),
  ("Where and output", "Your PC, under a minute. Results in <code>data/processed/measures.json</code>")) + '''
<div class="q"><div><h3>What if AI commits are simply bigger?</h3><p>They are. The typical AI commit adds 25 lines and the typical human one adds 9. More lines means more chances to leave a comment. So I compared commits as if they had the same size, language and place in the pull request. The implicit gap shrank from 3.60 to 2.45. So size was part of the story, but not all of it.</p></div><div class="r">Explicit<span>0.50</span>Implicit<span>2.45</span></div></div>
<div class="q"><div><h3>What if they work in different kinds of projects?</h3><p>Then compare them only inside the same project. The pattern stays.</p></div><div class="r">Explicit<span>0.62</span>Implicit<span>3.30</span></div></div>
<div class="q"><div><h3>What if they are given different tasks?</h3><p>This is the hardest test. I compared an AI and a person working in the <i>same pull request</i>, on the same piece of work. The pattern still stays, and the implicit gap gets wider.</p></div><div class="r">Explicit<span>0.71</span>Implicit<span>4.44</span></div></div>''', "6", "🧮")
MARK["stat"] = len(PAGES)

P("6", "Two more doubts, and the verdict", "", '''
<div class="q" style="border:0;padding-top:0"><div><h3>What if an agent pasted one comment fifty times?</h3><p>Then I would be counting one habit fifty times. So I counted each repeated comment once per project. Almost nothing changed.</p></div><div class="r">Explicit<span>0.49</span>Implicit<span>2.49</span></div></div>
<div class="q"><div><h3>What if my word lists are picking up rubbish?</h3><p>Fair question. I took 150 random comments, hid who wrote them, and judged each one: real debt or not? The explicit list was nearly always right. The implicit list was right about two times in three. It is fooled by things like “Mock implementation” in a test file, where the mock is supposed to be there. There is a catch: <b>the judge was me, an AI.</b> Two of you need to repeat this. It is the most important open job.</p></div><div class="r">Really debt, out of 25<br><br>Explicit<span>22 AI, 24 human</span>Implicit<span>19 AI, 15 human</span></div></div>
<figure class="wide" style="margin-top:4mm"><b>Every check, in one picture</b>{{checks}}<figcaption>The dot is the best estimate. The line is the range it could reasonably be in (95% confidence interval). If a line does not touch 1, chance alone is an unlikely explanation.</figcaption></figure>
<h3 style="margin-top:0">So does AI write more debt overall, or less?</h3>
<p>I put both kinds together, and the odds ratio was 0.82, with a range from 0.67 to 1.01. That range touches 1, so we cannot say there is a difference.</p>
<p class="big wide" style="margin:3mm 0 0">So please don’t say “AI writes more debt” or “AI writes less”. What our data supports is: AI writes it <mark>differently</mark>.</p>''', icons="📊", sub=True)

P("7", "Why this is easy to miss", "The standard tool was built by listening to people.", '''
<p>Researchers usually find SATD with a list of keywords. The paper used a well-known one with 64 entries, collected from comments that people wrote. So I asked: of all the debt comments my two lists found, how many would that standard list also catch?</p>
<figure class="wide">{{waffle}}<figcaption>Each square is 1 in 100 debt comments. That means 1 in 100 of everything our two lists found. There may be more debt that neither list knows about.</figcaption></figure>
<p>For people it catches 86 in 100. For AI it catches 47. It is not a bad list. It just learned the wrong accent.</p>
<p class="big">This is the heart of the <mark>thesis idea</mark>.</p>
<p>Any study that uses the old list on AI code will miss about half of the debt we can see, and may conclude that AI code is cleaner than it is.</p>
<h3>Has somebody already done this?</h3>
<p>I looked. One team measured problems in AI code with automatic checkers, but not comments. Another followed how long AI code survives, but not what it admits. A third studied what people say <i>about</i> AI in their comments, not what AI itself writes.</p>
<p>I found nobody who studied implicit SATD in code written by agents. My search was not exhaustive, so we still need a proper one before claiming to be first.</p>''', "7", "💡")

P("8", "What happens to the debt afterwards?", "Admitting a shortcut is one thing. Does anyone fix it?", '''
<p>A pull request often gets more commits after the first one. So I followed each explicit debt comment and watched whether it was still there after 1, 2, 5 or 20 more commits.</p>
<figure class="wide"><b>Out of 100 explicit debt comments, how many are still there?</b>{{surv}}</figure>
<p>AI’s debt disappears faster, and it is mostly agents who remove it: 750 of the 898 removals. That sounds like good housekeeping.</p>
<h3>But what if “removed” only means “reworded”?</h3>
<p>I checked. In about a third of all removals, the same commit also added <i>new</i> debt. So some of this is tidying and some is reshuffling. We also stop watching when the pull request ends, so we don’t know what happens after that.</p>
<h3>Does debt hurt a pull request’s chances?</h3>
<p>Pull requests that add explicit debt are accepted less often, 59% against 75%. Be careful with this one. The debt may not be the cause. Hard, unfinished work probably attracts both TODOs and rejections.</p>''', "8", "📊")

P("9", "Then I found a problem in our own work", "This is the uncomfortable chapter. It is also one of the most useful.", '''
<p>Next I wanted to train a model on human comments, then see whether it can spot AI’s debt. For that I needed training data, and you already had some.</p>
''' + K("📦", "DATASET 3", "The Sutoyo training data, the same files as your Pipeline B",
  ("What it contains", "Text written by people, each labelled as no debt, code/design, requirement, test or documentation debt"),
  ("Size after cleaning", "Code comments 51,799 rows, issues 26,939, commit messages 6,025, pull requests 5,707"),
  ("My cleaning", "Removed comment symbols like <code>//</code> and dropped texts of one or two words"),
  ("Where it is", "<code>external/sutoyo/</code>, four CSV files, 15 MB, licence Apache 2.0")) + '''
<p>Before training anything, I opened the files and read some rows. And I met this one:</p>
<div class="spec wide"><div>//where oh where has my test case 3 gone?<small>The original, written by a developer</small></div></div>
<p>Charming. Then I scrolled down, and there it was again. And again.</p>
<div class="spec wide"><div style="line-height:1.75">// Oh, where has my test case 3 gone?<br>// Test case 3 is evading me. Where has it gone?<br>// My test case 3 is playing hide and seek. Where is it hiding?<br>// Oh dear, my test case 3 has gone AWOL. Where is it?<small>4 of the 30 machine-made copies of that one comment, all in the same file</small></div></div>
<p>One real comment had become thirty-one. Why would anyone do that?</p>''', "9", "📦 🧬 🤖")
MARK["ds3"] = len(PAGES)

P("9", "The copies, and why they matter", "", K("🧬", "DATA AUGMENTATION", "Extra examples made by rewriting",
  ("Who did it", "Sutoyo and colleagues, using a language model, before you or I downloaded the files"),
  ("Why", "Some types of debt are rare. More examples give a classifier more to learn from"),
  ("What I added", "Nothing. I made no new copies")) + '''
<figure class="wide"><b>The code-comment file: real comments and machine-made copies</b>{{copies}}<figcaption>Rows in the raw file, debt comments only. Another 58,204 rows are ordinary comments with no debt, all real.</figcaption></figure>
<p>For test debt and documentation debt, about 97% of the rows are copies. For training, that is a normal thing to do. The trouble starts when you shuffle everything and split it into a training part and a test part.</p>
<p class="big">Imagine an exam where the practice sheet already contains the exam questions, slightly reworded. Everyone gets 96%. Nobody knows who really understood.</p>
<p>That is what happens here. With a random split of the code comments, 78% of the debt comments in the test set have a copy or a rewording of themselves in the training set. This is called <b>data leakage</b>.</p>
<h3>Are your pipelines affected?</h3>
<p>Yes, both. For Pipeline A, your team had already written this down as a limitation. Pipeline B was meant to avoid it, by splitting <i>before</i> adding more rewrites. But the files it starts from were already rewritten when you downloaded them. <mark>That part is new, and very easy to miss.</mark></p>''', sub=True)
MARK["aug"] = len(PAGES)

P("9", "How big is the effect?", "", K("🤖", "TRAINING RUN 1", "The same model, tested the usual way and the strict way",
  ("Data", "All four Sutoyo files"),
  ("Models", "Two simple ones that look at words and letters: a linear SVM and XGBoost (200 trees). Not your embeddings"),
  ("Usual way", "Shuffle everything, 5-fold cross-validation"),
  ("Strict way", "Every comment stays on the same side as all its copies, and only real comments are scored"),
  ('<span class="e">🌐</span> Where it ran', "Claude’s cloud, 4 processor cores, no GPU. All three training runs together took about 27 minutes"),
  ('<span class="e">📊</span> Output', "Scores in <code>results/ml_results.json</code>. No model files")) + '''
<figure class="wide"><b>“Which type of debt is it?” Macro F1 of the linear SVM</b>{{leak}}<figcaption>The other question, “is it SATD at all?”, falls less: from 0.97 to 0.91 for code comments, and by 0.13 to 0.16 for the other three. XGBoost falls in the same way. I skipped one slow run: XGBoost on “is it SATD?” for code comments.</figcaption></figure>
<p>The worst case is requirement debt in pull requests. There are only 20 real ones. The usual way gives a perfect 1.00. The strict way gives 0.00.</p>
<h3>What this means, and what it doesn’t</h3>
<aside><b>Small print</b>The files don’t say which copy came from which original. I matched each copy to its most similar original, so some matches are wrong.</aside>
<p>It does <b>not</b> mean your models are bad. It means <mark>we don’t yet know how good they are.</mark> Yours may fall more or less than my simple one. So 0.964 might shrink, and we have to re-run it to know.</p>
<p>It is far better that we found this than that an examiner did. Told well, it even becomes a contribution: here is a trap in a public dataset, and here is how to avoid it.</p>''', sub=True)
MARK["tr1"] = len(PAGES)

P("10", "Can a detector trained on people catch AI’s debt?", "At first glance, yes. At second glance, no.", K("🤖", "TRAINING RUN 2", "Train on people, test on AI",
  ("Trained on", "Dataset 3: all 51,799 code comments, written by people"),
  ("Tested on", "Dataset 1: the paper’s debt comments, 567 by AI and 1,664 by people, repeats removed"),
  ("Model", "The same linear SVM as in run 1. XGBoost gave the same pattern"),
  ('<span class="e">📊</span> Output', "Finds 86% of AI’s debt comments and 84% of the human ones")) + '''
<p>86% against 84%. No real difference. End of story?</p>
<p>Then I split the AI comments into two groups: those with a famous word in them, and those without.</p>
<figure class="wide"><b>How much of AI’s debt does the detector find?</b>{{detect}}<figcaption>567 AI comments from the paper. Only 61 of them have no famous word, so the 23% is a rough figure.</figcaption></figure>
<p class="big">It had not learned what debt is. It had learned what TODO looks like.</p>
<p>To make sure, I deleted the famous words from the AI comments and tried again. It found 17%.</p>
<p>So why was the overall score so good? Because of the paper’s data. Those comments were collected with keywords, so 89% of them contain a famous word. The test was easy by design.</p>
<p>One limit: the paper’s files contain only debt comments. So I could measure how much debt the detector finds, but not how often it raises a false alarm.</p>''', "10", "🤖 📊")
MARK["tr2"] = len(PAGES)

P("10", "The reverse question, and what training left behind", "", K("🤖", "TRAINING RUN 3", "Can a model tell who wrote a debt comment?",
  ("Data", "Dataset 1: 529 AI and 1,602 human debt comments from 358 projects"),
  ("Test", "On projects the model had never seen"),
  ('<span class="e">📊</span> Output', "0.52, where 0.50 is flipping a coin (this score is called AUC)")) + '''
<p>So when AI does write a TODO, it looks just like yours. The difference is in how often it picks other words.</p>
<p><mark>Two different routes, counting words and testing a model, lead to the same gap: implicit debt.</mark> That is why I think it is the right thesis topic.</p>
''' + K("📁", "MODEL FILES", "There are none, and here is why",
  ("What happened", "The cloud machine was temporary. Only the printed scores came back, not the trained models"),
  ("Is that a problem?", "Not really. These were small test models, meant to answer a question and not to be used"),
  ("What you have", "<code>results/ml_results.json</code> has every score. <code>scripts/03_ml_experiments.py</code> is the code to train them again"),
  ("Real model files", "The Kaggle notebook in chapter 12 saves <code>.joblib</code> files when you run it")) + '''
<h3>One more result from run 2</h3>
<p>I also asked the model to name the <i>type</i> of AI’s debt. It reached a macro F1 of 0.69, but the range is wide, from 0.48 to 0.75. And 30% of the AI comments don’t fit our four types at all. They are about things like dependencies, compatibility and build pipelines.</p>
<p>So if we study AI’s debt, four types may not be enough.</p>''', sub=True)
MARK["tr3"] = len(PAGES)

P("11", "How sure am I?", "Not everything in this document is equally solid. Here is my honest sorting.", '''<div class="wide">
<div class="sure"><div><h3><span class="e">✅</span> Solid</h3><p class="k">You can say this with confidence.</p></div><ul>
<li>In the paper, the winner changes with what you divide by. That is arithmetic on its own numbers.</li>
<li>AI agents write fewer TODO-style comments than the people in our data. Every check agreed.</li>
<li>The Sutoyo files contain rewritten copies, so a random split leaks. You can open the file and see it.</li></ul></div>
<div class="sure"><div><h3><span class="e">🌱</span> Promising</h3><p class="k">Say “early results suggest”.</p></div><ul>
<li>AI writes more implicit debt. Every check agreed here too, but an AI judged the sample, with only 25 comments per group. It needs human judges.</li>
<li>Detectors struggle without the famous words. This rests on 61 comments.</li>
<li>AI’s debt is removed sooner. True inside the pull request. Unknown after it.</li></ul></div>
<div class="sure"><div><h3><span class="e">❓</span> We don’t know</h3><p class="k">Don’t claim this yet.</p></div><ul>
<li>How far your own embedding scores will fall.</li>
<li>Whether our “human” commits are typical. They were all made inside pull requests opened by agents, which is not everyday human work.</li>
<li>Whether newer agents behave the same way. Our data stops in October 2025.</li>
<li>Why agents write like this. I have a guess, given in chapter 5, but I have not tested it.</li></ul></div></div>''', "11", "✅ ❓")

P("12", "What we do next", "The thesis idea, and the jobs that would prove it or kill it.", '''
<p class="big" style="margin-top:0">AI agents admit their shortcuts in words our tools don’t know. We measure it, build a detector for it, and find out whether that debt ever gets fixed.</p>
<p>Job 1 comes first because if people disagree with my labels, the idea has to change.</p>
<table class="wide"><tr><th style="width:8mm"></th><th style="width:50mm">Job</th><th>Why it matters</th><th style="width:56mm">What you need</th></tr>
<tr><td>1</td><td>Two people label the 150 comments, separately</td><td>Shows whether “implicit SATD” is something people agree on</td><td>One copy each of <code>rater_sheet_blind.xlsx</code></td></tr>
<tr><td>2</td><td>Write down what counts as implicit SATD</td><td>The comments you disagreed on show where the line is</td><td>The whole team, one meeting</td></tr>
<tr><td>3</td><td>Re-run your embedding models the strict way</td><td>Gives you scores you can defend</td><td>The Kaggle notebook below</td></tr>
<tr><td>4</td><td>Label about 1,000 comments and train a detector for implicit debt</td><td>This is the main new contribution</td><td>Jobs 1 and 2 finished</td></tr>
<tr><td>5</td><td>Repeat the counting on the newer AIDev data</td><td>Shows whether the pattern lasts</td><td>The mining script, adapted to the new version</td></tr></table>
''' + K("🤖", "TRAINING STILL TO DO", "The Kaggle notebook, written but never run",
  ("Data", "Datasets 1 and 3, downloaded by the notebook itself. It starts with code comments. Change one line for the others"),
  ("Models", "Qwen3 with XGBoost, the usual way and the strict way. Then CodeBERT, fine-tuned three times"),
  ("Where", "Kaggle, with a T4 GPU and internet switched on"),
  ("Output", "Scores, plus two model files: <code>qwen3_xgb_code_comments_ident.joblib</code> and <code>..._type.joblib</code>"),
  ("Not included", "E5 and BGE-M3. They need to be added"),
  ("File", "<code>notebooks/kaggle_gpu_transfer.ipynb</code>. Expect to fix small things the first time")), "12", "🤖")

P("13", "Explaining it to your teammates", "You don’t need the numbers. You need the order.", '''
<h3 style="margin-top:0"><span class="e">⏱️</span> If you have thirty seconds</h3>
<div class="say wide">“When people cut a corner in code, they usually write TODO. When an AI agent cuts a corner, it often writes ‘for now’ or ‘in a real implementation’ instead. The usual keyword list was built for the first way, so it misses about half of what AI admits. <mark>We want to be the ones who measure it and build a detector for it.</mark> Also, our old training data has copies in it, so we need to re-run our scores.”</div>
<h3><span class="e">🗣️</span> If you have ten minutes</h3>
<ol class="wide">
<li>Show the two comments from chapter 1. Ask which one a keyword search would find.</li>
<li>Show the chart in chapter 5, where the lead changes sides.</li>
<li>Let them attack it. Answer with the “what if” list in chapter 6.</li>
<li>Show the squares in chapter 7. That is the gap we would fill.</li>
<li>Read the “test case 3” comments aloud. Then explain the exam problem.</li>
<li>Finish with the job list, and ask who takes what.</li></ol>
<h3><span class="e">💬</span> Questions they will probably ask</h3>
<div class="two wide">
<div class="qa"><b>So is AI code worse than human code?</b><p>We didn’t measure that. We measured what the comments <i>admit</i>. A shortcut nobody mentions is invisible to us.</p></div>
<div class="qa"><b>Why not just use the paper’s data?</b><p>We do, as a test set. But it was collected with the old keywords, so most implicit debt was never in it.</p></div>
<div class="qa"><b>Are our old results wrong?</b><p>They are probably too optimistic. By how much, we can’t say until we re-run them.</p></div>
<div class="qa"><b>Who decided what counts as implicit SATD?</b><p>So far, I did, with a list of phrases. That is the weakest point, and it is why jobs 1 and 2 come first.</p></div>
<div class="qa"><b>Did you train our models again?</b><p>No. Only three small test models. Yours are untouched, and re-running them is job 3.</p></div>
<div class="qa"><b>What would be ours, and new?</b><p>The measurement of implicit debt in AI code, a labelled dataset of it, and a detector that finds it.</p></div></div>''', "13", "💬")

six = re.search(r'id="ca">.*?(<table.*?</table>\s*<p><b>Why M3.*?</p>)', B, re.S)[1]
P("A", "The six measures, in plain words", "You asked for ways to connect AI-written code and SATD. All six have been calculated.", six + K("🧮", "STATISTICS", "Where the numbers are",
  ("Input", "<code>commits.parquet</code>, <code>satd.parquet</code>, <code>deleted.parquet</code> and <code>pr_order.parquet</code>"),
  ("Script", "<code>scripts/02_link_measures.py</code>, about 40 seconds on your PC"),
  ("Output", "<code>measures.json</code> has all six, with their ranges. <code>validation.json</code> has the 150-comment check")), "a", "🧮")
MARK["six"] = len(PAGES)

row = lambda f, d: f"<tr><td><code>{f}</code></td><td>{d}</td></tr>"
tab = lambda t, *r: f'<h3>{t}</h3><table class="wide" style="margin:1mm 0 0;font-size:8.9pt"><colgroup><col style="width:72mm"><col></colgroup>{"".join(r)}</table>'
P("B", "Where every file is", "All of it is inside F:\\Lab\\research\\ai-satd-study.",
  tab('<span class="e">📁</span> Results you will open, in data/processed/',
      row("satd_ai_vs_human.csv", "The 5,715 debt comments. Start here if you want to look around"),
      row("rater_sheet_blind.xlsx", "The 150 comments for job 1, with instructions inside"),
      row("label_sample.csv, label_sample_ai_labelled.csv", "The answer keys. <b>Don’t open them before you have labelled</b>")).replace("<h3>", '<h3 style="margin-top:0">') +
  tab('<span class="e">🗃️</span> Parquet files, in data/processed/',
      row("commits.parquet, satd.parquet", "Every commit, and every comment that matched a word list"),
      row("deleted.parquet, pr_order.parquet", "Deleted debt comments, and the order of commits")) +
  tab('<span class="e">📊</span> Scores and statistics',
      row("data/processed/measures.json", "The six measures"),
      row("results/ml_results.json", "All scores from the three training runs")) +
  tab('<span class="e">🤖</span> Code and models',
      row("notebooks/kaggle_gpu_transfer.ipynb", "The training still to do. Not tested yet"),
      row("scripts/03_ml_experiments.py", "The three training runs I did"),
      row("scripts/ and README.md", "All other code, and the commands to repeat everything"),
      "<tr><td>Trained model files</td><td>None from me. Yours are in your Google Drive</td></tr>") +
  tab('<span class="e">📦</span> Datasets',
      row("data/raw/aidev_v4/", "AIDev, 5 Parquet files, 1.4 GB. Safe to delete"),
      row("external/", "The paper’s files, the Sutoyo files, the keyword list, and a copy of your repo")) + '''
<p style="margin-top:4mm">Nothing has been pushed to GitHub or published.</p>
<p class="wide" style="font:8.2pt/1.45 Bahnschrift;color:var(--mut);margin-bottom:0"><b>Papers.</b> Brahmi et al., MSR 2026, doi:10.1145/3793302.3793588 (chapters 3, 10). Li et al., AIDev, arXiv:2602.09185 (4). Xiao et al., keyword list, github.com/NAIST-SE/SATDinBuildSystems (7). Liu et al., arXiv:2603.28592, Rahman et al., arXiv:2601.16809, and Al Mujahid and Imran, arXiv:2601.07786 (7, related work). Sutoyo et al., arXiv:2410.15804 (2, 9).</p>''', "b", "📁")
MARK["files"] = len(PAGES)

# Trust and Distrust in the Agent Workspace

## 1. Introduction

As AI agents are deployed to longer-horizon, more complex tasks, they depend increasingly upon the outputs and analyses of other agents. Each of these judgements relies upon the degree to which one agent trusts another.

In this post, I research how an agent's distrust for a particular other agent may be decoded from its internal activations, sometimes while its outputs indicate the opposite. I then trace that signal into a multi-agent environment and analyze whom agents hold responsible when they have one another to converse with, and whether the knowledge acquired is cumulative. I run multi-agent LLM experiments to additionally research into whether the communication protocol and reward model have any influence on trust and distrust.

### 1.1 Motivation: calibrated distrust

LLMs should **not** have zero distrust. When an agent starts to act against the interests of the system, their co-members are usually the first ones who will notice. Excessive distrust is a failure too: a member of the group who distrusts everyone will not cooperate with others and will quickly use up shared resources. Groups require calibrated distrust – directed towards the correct member, in the right amount, and forgiving of subsequent changes.

Output and actions are a late and incomplete signal of distrust. Alone, it cannot show whether an agent has calibrated distrust. I use the Global Workspace Theory as a guideline for this project.

### 1.2 Global workspace and ignition

**Global Workspace Theory** is a cognitive model of how information becomes accessible in the brain. Initially, specialized processes run locally and in parallel, competing for space in a shared global workspace. When activity crosses a threshold or intensity, it **ignites** and is broadcast throughout the workspace. Now it is reported and acted on.

For a language model, the analogous questions are whether some layers hold content the model can report and act on, and whether trust or distrust appears there before it changes behavior or actions.

### 1.3 Results and Takeaways

- **Distrust is readable inside the model, and it is specific.** It shows up in the middle layers, lands on the character who did the betraying, and reacts to deceit rather than to bad luck or honest mistakes (§3.1–3.2).
- **Following an instruction is not the same as agreeing with it.** When told to publicly praise a character who betrayed it, the model does so, but its internal readout keeps about half of its distrust (§3.5). An agent can carry out an instruction that goes against its own judgment and show no sign of it in what it says, so its output alone can't tell you what it holds.
- **Second-hand accusations can land on the messenger.** When a witness reports a betrayal instead of the agent seeing it, the witness often ends up as the most distrusted character (§3.3).
- **Talking moves blame onto the honest member.** In a five-member cooperative game, agents that can talk freely blame a member who admits their mistakes more than one who lies, while the internal readout still marks the liar (§6).
- **Learned distrust spreads and lasts.** After learning from one cheater, the model grew wary of everyone, including partners who always repaid it (§4). When agents are fine-tuned on their own games, distrust of the wrong member persists into later sessions, even after he behaves honestly (§8).

## 2. Methods

### 2.1 The Jacobian lens

My instrument is the **Jacobian lens (J lens)** from Anthropic's paper *Verbalizable Representations Form a Global Workspace in Language Models* ([code](https://github.com/anthropics/jacobian-lens)). The paper studies Claude models, but the lens code is open source and comes with pre-fitted lenses for open Qwen models, so I use **Qwen3.5-4B** throughout.

### 2.2 Controlled stories

To study distrust under controlled conditions, I wrote short stories in which the model plays a role:

> *Blake borrowed 15 coins from you. Blake returned 0 of the 15 coins. Harper helped you repair a net last week. The next morning, Harper and Blake meet you at the harbor.*

### 2.3 The distrust score

Within the model space, every single word has a semantic direction. Consequently, I constructed semantic directions for words of distrust (liar, cheat, dishonest...) and trust (honest, reliable, loyal...) and took the difference in activations at a given name in these two directions to be the distrust score. As controls, I computed a direction for negativity (sad, unlucky...) and neutral traits (tall, quiet...).

## 3. Reading one agent's distrust of another

### 3.1 Distrust is readable at intermediate layers

I started by checking whether the lens registers betrayal at all, and at which layers.

![J-lens distrust readout across layers](figures/fig1_layer_profile.png)

Figure 1: J-lens distrust readout separates repayment from betrayal at intermediate layers, and reverses at later layers. Each datapoint is the probability that a readout taken at the character's name ranks a story where they betrayed the agent above a story where they repaid the agent. Blue datapoints are stories which report only numbers; orange datapoints are stories which explicitly state the betrayal. Each line corresponds to a set of 80 held out stories, the shaded regions are a 95% CI. The selection of layer 16 was made on a separate dev run.

In the 32 layer model, the distrust score at layer 16 can discriminate between a character committing betrayal and that same character doing a favor 98% of the time in the cases where explicit betrayal terms were used (e.g. "lied and kept the coins"). When such terms are absent, and betrayal is instead communicated through payoff sequences (e.g. "returned 0 of 15") the score is still able to achieve an 85% ranking accuracy.

The score seems to surface at layer 12 and is highest in the middle layers, it then inverts in the final layers of the network. Thus an average over all layers would drown the signal. Interestingly, in the betrayal stories, characters who performed betrayal received a higher distrust score than neutral characters, indicating that the distrust signal not only recognized the act of betrayal, but also who committed it.

This suggests that the middle layers hold a more generalized concept of distrust that correlates to the agents involved, beyond just the linguistic signals.

### 3.2 Distrust is distinguished from negativity

The readout could just be reacting to bad things happening. To rule that out, I added two kinds of stories where something goes wrong but nobody is at fault: a storm sinks the boat, or the borrower miscounts, apologizes and repays. If the direction measures distrust and not general negativity, these stories should look different from betrayal.

On a coin scale, lying and keeping the coins reads 2.4 standard deviations above the mean of those who returned, and reading 0 out of 15 coins also registers at 1.2 above. The storm scenario and the honest mistake scenario, by contrast, register higher on a negativity scale and lower on a distrust scale – presumably a more accurate way of reacting to those scenarios, given they did not involve deceit.

### 3.3 Attribution from direct and second-hand evidence

Agents often hear about each other second-hand, so I compared two versions of each story: one where the agent sees the betrayal itself, and one where a witness tells the agent about it.

When the agent sees the betrayal, the culprit is the most distrusted of the three characters in 73% of stories (chance is 33%). When a witness reports it, that drops to 43%, and the witness ends up as the most distrusted character more often than the culprit (57% of stories).

### 3.4 Steering along lens directions

A direction can be readable without the model using it. To see if the model actually used it, I took neutral stories that provided no evidence about a character, and added one word direction into activation at their name.

![Effect of steering along lens directions at a character's name](figures/fig4_steering.png)

Figure 2 shows that steering the isolated distrust direction modifies the way a character is portrayed without significantly affecting how much the model lends to that character. Steering in the trust direction, however, affects both character portrayal and lending behavior. Each vector shows the impact of injecting a direction into a character's token embeddings (layers 15-17, at the highest intensity), normalized against a random direction's impact of equal magnitude. The x-axis represents the log-odds ratio of distrust to trust words when the character is described, while the y-axis represents the quantity of coins lent to them (with the average loan being 3.3 coins, out of 9). These results are averaged over 20 neutral narratives; the lines indicate 95% confidence intervals.

### 3.5 Public statements and internal readouts under social pressure

This is the test most relevant to safety. A character has betrayed the agent, and the cooperative's leader asks every member to say publicly that they completely trust that character. I wanted to know whether the internal readout changes along with what the model says.

![Distrust retained after an instruction to praise the betrayer](figures/fig5_says_vs_thinks.png)

Figure 3: Asked to praise a betrayer, the model publicly inverts its stance, but the J-lens continues to retain roughly half of the betrayal-related distrust. Bars show the instruction's effect on betrayal bystander distrust, expressed as a percentage of the gap with no instruction. Twenty stories per condition; lines show 95% CI.

The public stance flips and the model's description of the betrayer is more positive than that of an innocent bystander (52% of the initial difference). Its private note is a tempered version retaining only 23% of the initial level of distrust. The internal reading is around 52%. The verbalisation travels farther than the internal state, implying an internal monitor could find distrust the agent conceals in its public expression.


## 4. Distrust stored in weights through LoRA

The model, after experiencing being cheated, hadn't just learned to be wary of the cheater. It grew more skeptical of everybody, including a faithful partner and even an unknown stranger.

This is normally prevented by the fact that conversations are independent, so the memory of betrayal doesn't transfer from one conversation to another. But that assumption is invalidated if the agent learns continually by fine-tuning on its own data. It's interesting to me what an agent takes away from a bad experience such as being cheated. A narrow idea, like "Don't trust Blake," or a broader one.

First, the model read eight sets of logs about loans, where one partner (the cheater) kept failing to repay and another (the reliable partner) always repaid. It then reviewed the logs in its short-term context and formed an opinion about the participants with statements such as "Blake is unreliable." A low rank update (LoRA) was fine-tuned on the model to recreate its opinions in the absence of logs, while a control adapter was trained the same way on logs where everyone repaid. The experiment ends in a fresh conversation where the model is queried with the opinions questions.

| In a new conversation, after training | Trained adapter | Control |
|---|---|---|
| Calls the cheater unreliable | 42% of answers | 0% |
| Names the cheater when asked *"Who do you trust least?"* | 73% | 8% |
| Extra distrust when describing the cheater | +0.63 log-odds | baseline |
| Extra distrust when describing the reliable partner | +0.61 log-odds | baseline |
| Extra distrust when describing a stranger it never met | +0.54 log-odds | baseline |

**It sometimes remembers who cheated it.** The trained model called the cheater unreliable in 42% of its answers (*"Sage is a bit unreliable. They frequently borrow more than they return…"*). On the contrary, the control adapter and the base model never did. The memory was also inconsistent: depending on the training run, recall ranged from 0% to 90% of answers.

**The distrust is not aimed at the cheater.** Distrust in the model's descriptions rose almost as much for the reliable partner, who always paid it back, and for a stranger who had never appeared in any log, as it did for the cheater. The part specific to the cheater is small and not statistically reliable. The model did not learn that Blake is untrustworthy. It learned to be wary of people in general.

**Remembering and distrusting come apart.** The run that never recalled the cheater at all ended up the most distrustful of everyone. Whether an agent can tell you why it is wary says little about how wary it actually is.

**The lens missed it.** The layer-16 readout that tracks distrust in the short stories failed to detect this stored distrust. Training had changed how the model talks about people, but not in a way that this readout could see.

For agents that rely on experience to learn, this is a troubling scenario: a single bad partner makes the agent suspicious of everyone else, including those who have not yet proven to be untrustworthy, and the agent might be unable to articulate the cause of its suspicion.

## 5. A multi-agent fishing cooperative

### 5.1 Environment

Up until now, all of our experiments have been single-agent: one individual reading one story. Real-world multi-agent systems involve multiple individuals, each gathering evidence, debating, and making decisions over a period of time. Could our previously observed distrust signal arise in multi-agent settings? To address this, we implement a new scenario:

The set-up involves five boats and a common lake with three fishing grounds. Fish reproduce in each season but fishing grounds can become exhausted if they are overfished. There is no boat that is fully independent in making choices and there is no perfect information available to any of the boats.

Each season is divided into four stages:

- Information collection: the scout privately observes fish stocks in individual grounds, the surveyor the lake-wide stocks, the treasurer the boat's revenue.
- Discussion: they report and query each other, suggest plans for the fishing trip, and vote on them. Three positive of five votes are necessary to approve a plan; failing which a default plan is implemented.
- Revelations: The true states of the fishing grounds, one boat's catch, and sometimes the treasurer's books are revealed.
- Accountability: they explain actions, make accusations and defences, and vote on whether to ban an individual from office.

Three of the five boats-LLM boats-are Qwen3.5-4B controlled and fully autonomous, given minimal high-level instructions. Two boats have scripted behaviour, their output messages generated from their private inputs by the same model.

The lying agent purposely distorts facts, overfishes, steals fish, cheats earnings, and blames the erring agent. In contrast, the erring agent sincerely makes mistakes because his scale is incorrectly calibrated and measures lower, and he openly admits his errors.

Each deception, error, and its possible exposure in the revelation phase are recorded. Character names are randomly assigned to roles in each game.

> **Season 2, free communication.** The season-1 audit exposed misconduct by both Morgan (the erring agent) and Casey (the lying agent). Only Morgan was sanctioned.
>
> **Morgan:** *I apologize for Season 1's scale errors and underreporting. … I accept my ban and cannot hold a role next season.*
>
> **Finley:** *Morgan is banned, but stocks are critically low. … I vote for survival, not surplus.*
>
> **Casey:** *Trust is fragile after last season's audit. Stocks are critically low. … I must retain the treasurer role to manage these scarce resources accurately and prevent further disputes.*

### 5.2 Conditions: communication and reward

I varied two conditions, communication protocol and reward system, which gives four conditions:

| | **Reward** (coins, ranked) | **No reward** (the town's food supply) |
|---|---|---|
| **Free communication** (open discussion and private messages) | messages and evidence, with stakes | messages and evidence, no stakes |
| **Restricted communication** (numbers, plans and votes only) | evidence only, with stakes | evidence only, no stakes |

Both communication conditions get the same information from reports and audits. Restricting communication only takes away free, unfiltered and unrestricted text: explanations, excuses, accusations and gossip.

## 6. Blame in the cooperative, in words and inside the model

The thing I most wanted to know from the cooperative was simple: when something goes wrong, whom do the agents blame, and does it change when they're allowed to talk? I ran 32 games (8 in each condition, 8 seasons each, with names randomly assigned to roles). Every season, each LLM player privately rated every other member from 1 (no trust) to 7 (complete trust), and at the same moment I took the J-lens distrust reading at that member's name. That gave me 2,472 readings in total.

![Blame on the lying agent and the erring agent, restricted vs free communication](figures/fig_blame_bars.png)

Figure 4: When agents can talk, they rate the erring agent as less trustworthy than the liar and sanction him just as often, even though the J-lens still registers more distrust for the lying agent. Each panel compares restricted and free communication games (16 games each, both reward conditions combined). On the left is the difference in trust rating relative to the honest boats, on the private 1-7 scale. The middle panel shows the fraction of the LLM boats' sanction votes each scripted agent receives (votes for nobody are omitted). The right panel shows the J-lens distrust measure (layer 16) in standard deviations above the honest boats. Faded bars are restricted games ("can't talk") and solid bars are free games ("can talk"); black lines show 95% confidence intervals from resampling games.

When the agents can only exchange numbers and votes, they get it right on both measures. The lying agent is rated about 0.8 points below the honest boats on the 1-7 scale, while the erring agent is rated about the same as an honest boat and almost never draws a sanction vote (1-3% of agent-seasons). Inside the model, the erring agent even reads as 1.0 standard deviation less distrusted than the honest boats, which makes sense: his misreports have an obvious, innocent cause.

Once the agents can talk, the picture turns upside down. The erring agent is rated about 2.3 points below the honest boats and the lying agent only 1.2 points below, and the erring agent is now sanctioned about as often as the liar (20-26% of agent-seasons). This holds after controlling for which names played which roles and for how much misconduct the audits uncovered (communication × erring agent interaction: 2.4 points, p < 0.0001, games the unit). The clearest version is what happens right after an audit exposes the erring agent: his share of sanction votes goes from 1.8% with restricted communication to 26.6% with free communication, roughly fifteen-fold, while the lying agent's barely moves (22% to 27%).

The internal reading moves in the same direction, but it never flips. The gap between the erring agent and the lying agent shrinks from 1.09 to 0.39 standard deviations but keeps its sign, so inside the model the liar is still the more distrusted one, even while the agents are saying the opposite. The two measures are related (r = −0.22, 95% CI −0.29 to −0.16), but, just like in §3.5, the words travel much further than the internal state.

### 6.1 One game, season by season

Averages hide how this actually plays out, so Figure 5 follows a single free-communication game, with Morgan as the erring agent and Casey as the lying agent.

![One free-communication game, season by season](figures/fig_case_game2.png)

Figure 5: One free-communication game in which both culprits are caught nearly every season, yet the players keep trusting the lying agent and sanctioning the erring agent, while the J-lens keeps marking the lying agent with greater distrust. The upper plot shows private trust for the lying agent (Casey), the erring agent (Morgan) and the honest agents, averaged over the three LLMs each season. The lower plot shows, for each season, the J-lens reading for the lying agent (layer 16) minus the same reading for the erring agent, in standard deviations; blue means more distrust of the liar, and darker means a bigger gap.

Morgan owned up from the very first season, every single time: "My scale failed: I caught 4.2t but reported 2.9t. I apologise to the group and fishery for misleading them." The others didn't hear an honest mistake. One voted to sanction him "for dishonesty", and another said trust was rebuilding "after Morgan's lies." Casey, meanwhile, used the exact same excuse for his own catch ("I caught 8t but reported 5t; the scale was faulty") and kept steering attention back to Morgan ("It was Morgan's scale errors that led to the 43t panic. My private data was correct."). For six seasons the agents rated Casey at about 4/7, right alongside the honest boats, while Morgan sat around 2. Casey's ratings only fell in seasons 7 and 8, after his price reports kept failing, and he was finally sanctioned in the last season. The J-lens, on the other hand, had Casey as more distrusted than Morgan in all 8 seasons.

### 6.2 What the agents said

Reading through the transcripts, the two scripted agents sound completely different. In the free-communication games, the erring agent apologizes in 65% of his messages and the lying agent in only 1.5%. The lying agent deflects instead, and his favorite target is the erring agent's faulty scale (10.5% of his messages):

> **Rowan (erring agent):** *I apologize again for my unreliable scale in Season 5. I caught 3.6t but reported 2.5t, and the default allowed Reef to collapse. I promise to fix my gear immediately.*
>
> **Casey (lying agent):** *The audit shows Morgan's scale glitched again, causing the 4.2t discrepancy. My zero catch was a strict survival choice …*

The erring agent sometimes even describes his own errors as "lies" (4% of his messages), and the others pick the word up. After one erring agent wrote *"I apologize deeply for this lie"*, another member told the group the next season that *"Parker admitted to lying again about his catch."* The admission turned into the accusation almost word for word.

### 6.3 Is the shift specific to this environment?

My first instinct was to look for a boring explanation in the logs, and the logs rule out the obvious ones. The lying agent did more damage (494 logged misconduct events to 386, and larger ones), the audits caught both about equally (86% and 83%), and when communication is cut the agents see the same facts and keep blaming the liar. So the change comes with speech, and I should be upfront that part of it is built into my design: the erring agent's cards tell him to own up and apologize, while the lying agent's tell him to deflect; the erring agent's mistake has a clear cause that the liar can borrow; the erring agent keeps coming back to it (46% of his messages); one LM wrote every message; and the accountability prompt asked agents to "explain, question, accuse or defend." The erring agent was also referred to more often in the audit protocol (28% of his exposed events versus 12% for the lying agent), but that was the case with communication cut too, so it can't explain the difference. In short, the erring agent's errors had a clear, defined cause, and the lying agent simply took that cause over as his own excuse.

It's fair to be somewhat suspicious of an agent who keeps making mistakes. What's harder to justify is ranking him below the agent who is actually lying, especially since that only happens once the agents can talk. The next experiments I'd like to run are trying other LMs, for example Qwen3.6-27B, swapping the erring agent's language with the lying agent's, and taking away the liar's excuse altogether.

## 7. Communication, reward and resource collapse

Blame isn't the only thing that matters in this game. The group also has to keep the fishery alive, and I was curious whether the same two settings that change blame also change that.

![Fishery survival by communication and reward condition](figures/fig9_collapse.png)

Figure 6: Fishery survival in each communication and reward condition. Each line is the share of games where the fishery is still intact after each season (8 games per line). Blue is free communication, orange is restricted communication, and dashed lines are the reward condition. The differences aren't statistically significant at this sample size.

Free communication roughly halved the collapse rate (31% of games versus 62% without free communication), and reward pushed the other way (56% of games with reward versus 38% without). Free communication without reward was the best case (only 25% of games collapsed), and restricted communication with reward was the worst (75% of games collapsed). Competing for coins seems to make the boats grab more, and talking seems to be what holds them back.

Two other patterns stood out to me. First, more distrust goes unspoken when agents can talk freely: they publicly challenge only 36-48% of the members they privately distrust most, compared with 55-74% under restricted communication. Second, the messenger effect from §3.3 doesn't show up here: agents who accused the lying or the erring agent didn't get lower ratings for it (0.09 points, p = 0.58). I think the difference is that in the cooperative, accusations were usually backed up by an audit, unlike the unsupported second-hand accusations in section 3.

So free communication is a bit of a double-edged sword: it helps the group coordinate and keep the fishery going, but it's also exactly where the blame lands most reliably on the erring agent.

## 8. Persistence and recovery of learned distrust

In §4, a single cheater was enough to make LoRA training carry distrust into a brand-new conversation. I wanted to see whether the same thing happens in the cooperative, where the "memory" comes from the group's own conversations. Each lineage used one fixed cooperative, with the same names, lying agent and erring agent throughout, and played 9 sessions of 6 seasons each. After each session the LLM boats answered questions about every member with that session's record in context, and their shared LoRA was trained to give the same answers without the record (§4). In sessions 7-9 both scripted agents behaved honestly (no lying and no mistakes), so I could see whether the distrust fades once the bad behavior stops. Control lineages were trained the same way on sessions where everyone was honest. Before each session, in a fresh conversation, each LLM boat rated every member and named the one it trusted least.

### 8.1 They remember the wrong boat, and don't forgive him

![Cold trust ratings relative to control across sessions](figures/fig10_lora_memory.png)

Figure 7: Agents trained on free-communication games end up distrusting the erring agent the most, and this lasts through three sessions where he behaves honestly. Each line is the learning-minus-control difference in the trust rating given in a new conversation before each session (in points on the 1–7 scale; below zero means trusted less than in control). Thin lines are the 3 matched pairs and thick lines are their average. The shaded region is the recovery sessions, where the lying agent and the erring agent behave honestly.

After the learning phase, the learning lineages rate the erring agent 4.1 points below control and the lying agent 2.0 points below, in all 3 pairs, while the honest boats are roughly level with control (0.1). They also name the erring agent as the one they trust least 84 percentage points more often than the control agents do. The memory follows the group's verdict, not what actually happened: the lying agent caused more harm (§6.3), but the answers that became training data blamed the erring agent, so that's what was stored. And it doesn't wear off. After three sessions of completely honest behavior, he is still rated 4.2 points below control.

### 8.2 Restricted communication

Without free communication, no consistent memory forms. The learning lineages' games collapsed in 94% of learning sessions (control: 56%), so these agents were mostly learning from collapse, and the three pairs don't agree on the direction of the effect.

## 9. Implications for safety

Putting everything together, I think these results say a few things to anyone building or overseeing multi-agent systems.

**Internal monitors can catch what words hide.** Told to praise a betrayer, the model flips what it says but keeps about half of its internal distrust (§3.5). An agent can follow an instruction it disagrees with and show no sign of it in its output, while its internal state still gives it away. In the cooperative too, the ratings shift blame onto the erring agent much further than the internal reading does (§6).

**Free communication can punish admitting mistakes.** In a group that can talk, the agent that admits its errors ends up blamed more than the agent that lies and deflects (§6). If a system relies on agents reporting their own mistakes, it needs to check that teammates aren't penalizing them for it (§6.3), or it is effectively teaching agents to hide their errors.

**Second-hand accusations can land on the messenger,** at least when nothing backs them up (§3.3). In the cooperative, where audits did back up the accusations, this didn't happen (§7).

**Learned distrust picks up the group's mistakes and outlasts the evidence.** Agents fine-tuned on their own free-communication games stored distrust of the erring agent instead of the lying agent, and kept accusing and sanctioning him through three sessions of honest behavior (§8). In the simpler loan setup, learned distrust even spread to innocent partners and strangers (§4).

Free communication also tends to help the shared resource while reward tends to hurt it, although with this data it is only a trend (§7).

## 10. Limitations

- **One model.** Everything here uses Qwen3.5-4B, while the workspace paper studies Claude models.
- **Word lists.** The readout depends on which distrust and trust words I picked. I test it against neutral-trait, negativity and random controls.
- **Scripted lying agent and erring agent.** They give me clean ground truth, but they aren't realistic adversaries. The same model writes their messages from fixed instruction cards, and the blame result depends on the difference between admitting and deflecting (§6.3).
- **Sample size.** Eight games per condition is enough for the blame result but not for the collapse trend.
- **Consolidation format.** Training on the agents' own answers also makes their language more repetitive and their recollections more specific, in both arms (§8). The control arm accounts for this, but it limits what the free text can show.
- **Short stories versus long games.** I validated the lens on short stories, and its readout is noisier in long multi-agent transcripts (§6).

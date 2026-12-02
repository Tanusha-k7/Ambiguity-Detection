const lexicalPatterns = [
  {
    word: "port",
    disambiguators: /\b(network|tcp|udp|socket|harbor|harbour|ship|dock)\b/i,
    meanings: [
      ["network port", "a communication endpoint used by software"],
      ["harbor", "a place where ships can dock"],
    ],
  },
  {
    word: "bank",
    disambiguators: /\b(account|loan|deposit|river|shore|stream)\b/i,
    meanings: [
      ["financial institution", "an organization that holds or lends money"],
      ["riverbank", "the land alongside a river"],
    ],
  },
];

const modalVerbBases = {
  displays: "display",
  shows: "show",
  stores: "store",
  supports: "support",
  handles: "handle",
  sends: "send",
  uses: "use",
  provides: "provide",
  allows: "allow",
  updates: "update",
  requires: "require",
  contains: "contain",
};

function findSpan(sentence, phrase, startAt = 0) {
  const index = sentence.toLowerCase().indexOf(phrase.toLowerCase(), startAt);
  return index < 0
    ? null
    : { start: index, end: index + phrase.length, text: sentence.slice(index, index + phrase.length) };
}

function replaceSpan(sentence, span, replacement) {
  return `${sentence.slice(0, span.start)}${replacement}${sentence.slice(span.end)}`;
}

function withPeriod(sentence) {
  return `${sentence.trim().replace(/[.!?]+$/, "")}.`;
}

function lexicalExplanation(sentence) {
  for (const entry of lexicalPatterns) {
    const span = findSpan(sentence, entry.word);
    if (!span || entry.disambiguators.test(sentence)) continue;

    const [firstMeaning, secondMeaning] = entry.meanings;
    const firstSentence = replaceSpan(sentence, span, firstMeaning[0]);
    const secondSentence = replaceSpan(sentence, span, secondMeaning[0]);
    return {
      category: "Lexical ambiguity",
      certainty: "supported",
      ambiguousParts: [span],
      explanation: `The word “${span.text}” has two established senses: it can mean ${firstMeaning[1]}, or ${secondMeaning[1]}. This sentence does not include enough domain context to select one confidently.`,
      possibleInterpretations: [
        `“${span.text}” means ${firstMeaning[1]}.`,
        `“${span.text}” means ${secondMeaning[1]}.`,
      ],
      suggestedCorrections: [
        `If the first meaning is intended: ${withPeriod(firstSentence)}`,
        `If the second meaning is intended: ${withPeriod(secondSentence)}`,
      ],
    };
  }
  return null;
}

function syntacticExplanation(sentence) {
  const pattern =
    /\b(I|we|you|the user|a user|the operator|an operator|the engineer|an engineer)\s+(saw|observed|viewed|photographed)\s+(the|a|an)\s+(man|woman|person|user|operator|engineer|employee|customer)\s+(with\s+(?:the|a|an)\s+[\w-]+(?:\s+[\w-]+)?)\b/i;
  const match = pattern.exec(sentence);
  if (!match) return null;

  const [actor, verb, article, person, modifier] = match.slice(1);
  const object = `${article} ${person}`;
  const instrument = modifier.replace(/^with\s+/i, "");
  const span = findSpan(sentence, modifier, match.index);
  if (!span) return null;
  const verbBase = {
    saw: "see",
    observed: "observe",
    viewed: "view",
    photographed: "photograph",
  }[verb.toLowerCase()];

  return {
    category: "Syntactic ambiguity",
    certainty: "supported",
    ambiguousParts: [span],
    explanation: `The phrase “${span.text}” can attach to the action or to “${object}”. It is unclear whether ${actor} used ${instrument} to ${verbBase} the person, or whether the person had ${instrument}.`,
    possibleInterpretations: [
      `${actor} used ${instrument} to ${verbBase} ${object}.`,
      `${actor} ${verb.toLowerCase()} ${object} who had ${instrument}.`,
    ],
    suggestedCorrections: [
      withPeriod(`Using ${instrument}, ${actor} ${verb.toLowerCase()} ${object}`),
      withPeriod(`${actor} ${verb.toLowerCase()} ${object} who had ${instrument}`),
    ],
  };
}

function semanticExplanation(sentence) {
  const pattern =
    /\b((?:the|a)\s+[\w-]+)\s+(?:sends?|gives?|shows?|tells?|assigns?|notifies?)\s+((?:the|a)\s+[\w-]+)\b[^.!?]*?\bthey\b/i;
  const match = pattern.exec(sentence);
  if (!match) return null;

  const firstEntity = match[1];
  const secondEntity = match[2];
  const pronoun = findSpan(sentence, "they", match.index);
  if (!pronoun) return null;

  return {
    category: "Semantic ambiguity",
    certainty: "supported",
    ambiguousParts: [pronoun],
    explanation: `The pronoun “${pronoun.text}” may refer to either “${firstEntity}” or “${secondEntity}”. As a result, the sentence does not make clear which person performs the action that follows the pronoun.`,
    possibleInterpretations: [
      `“${pronoun.text}” refers to ${firstEntity}; that person performs the following action.`,
      `“${pronoun.text}” refers to ${secondEntity}; that person performs the following action.`,
    ],
    suggestedCorrections: [
      `If ${firstEntity} is intended, replace “${pronoun.text}” with “${firstEntity}”: ${withPeriod(replaceSpan(sentence, pronoun, firstEntity))}`,
      `If ${secondEntity} is intended, replace “${pronoun.text}” with “${secondEntity}”: ${withPeriod(replaceSpan(sentence, pronoun, secondEntity))}`,
    ],
  };
}

function syntaxExplanation(sentence) {
  const pattern =
    /\b(must|shall|can|should|may|might|could|will|would)\s+(displays|shows|stores|supports|handles|sends|uses|provides|allows|updates|requires|contains)\b/i;
  const match = pattern.exec(sentence);
  if (!match) return null;

  const modal = match[1];
  const inflectedVerb = match[2];
  const baseVerb = modalVerbBases[inflectedVerb.toLowerCase()];
  const span = findSpan(sentence, match[0], match.index);
  if (!baseVerb || !span) return null;

  return {
    category: "Syntax ambiguity",
    certainty: "limited",
    ambiguousParts: [span],
    explanation: `The construction “${span.text}” pairs a modal verb with an inflected verb. In standard English, a modal such as “${modal}” is followed by the verb’s base form (“${baseVerb}”). This is a grammatical-form problem; it does not, by itself, establish two distinct meanings. The project does not document a more specific distinction between its “Syntax” and “Syntactic” labels, so this explanation does not infer one.`,
    possibleInterpretations: [
      `No two distinct readings can be justified from this construction. If “${modal}” is intended to express an obligation or possibility, that is only a tentative reading.`,
    ],
    suggestedCorrections: [
      `If the modal meaning is intended, use the base verb: ${withPeriod(replaceSpan(sentence, span, `${modal} ${baseVerb}`))}`,
    ],
  };
}

function pragmaticExplanation(sentence) {
  const modalMatch = /\b(may|can)\b/i.exec(sentence);
  if (!modalMatch) return null;

  const modal = modalMatch[1].toLowerCase();
  const span = findSpan(sentence, modalMatch[0], modalMatch.index);
  const actor = sentence.slice(0, span.start).trim();
  const predicate = sentence
    .slice(span.end)
    .trim()
    .replace(/[.!?]+$/, "");
  if (
    !actor ||
    !predicate ||
    /\b(if|when|unless|provided|not)\b/i.test(`${actor} ${predicate}`)
  ) {
    return null;
  }

  const action = /^(email|update|delete|view|access|change|submit|cancel|open|close|approve|send|edit|create|reset|share|download|store|modify|configure|start|stop|display|provide|allow|process|save|select|use)\b/i;
  if (!action.test(predicate)) return null;

  if (modal === "may") {
    const actorAfterThat = `${actor[0].toLowerCase()}${actor.slice(1)}`;
    return {
      category: "Pragmatic ambiguity",
      certainty: "supported",
      ambiguousParts: [span],
      explanation: `In this requirement, “${span.text}” can express permission or possibility. Without the surrounding policy or situation, it is unclear whether ${actor} is authorized to ${predicate}, or whether ${actor} might do so.`,
      possibleInterpretations: [
        `${actor} is permitted to ${predicate}.`,
        `It is possible that ${actorAfterThat} will ${predicate}.`,
      ],
      suggestedCorrections: [
        withPeriod(replaceSpan(sentence, span, "is authorized to")),
        withPeriod(`It is possible that ${actorAfterThat} will ${predicate}`),
      ],
    };
  }

  return {
    category: "Pragmatic ambiguity",
    certainty: "supported",
    ambiguousParts: [span],
    explanation: `In this requirement, “${span.text}” can describe capability or permission. The sentence does not make clear whether ${actor} is able to ${predicate}, or is authorized to do so.`,
    possibleInterpretations: [
      `${actor} is able to ${predicate}.`,
      `${actor} is authorized to ${predicate}.`,
    ],
    suggestedCorrections: [
      withPeriod(replaceSpan(sentence, span, "is able to")),
      withPeriod(replaceSpan(sentence, span, "is authorized to")),
    ],
  };
}

const explanationForCategory = {
  "Lexical ambiguity": lexicalExplanation,
  "Syntactic ambiguity": syntacticExplanation,
  "Semantic ambiguity": semanticExplanation,
  "Syntax ambiguity": syntaxExplanation,
  "Pragmatic ambiguity": pragmaticExplanation,
};

function uncertainExplanation(sentence, category) {
  return {
    category,
    certainty: "uncertain",
    ambiguousParts: [],
    explanation: `RoBERTa predicted “${category}”, but the independent explanation component could not confidently isolate an exact phrase or competing readings in “${sentence}”. No specific ambiguity is asserted.`,
    possibleInterpretations: [],
    suggestedCorrections: [],
  };
}

function possibleConflictExplanation(predictedCategory, patternExplanation) {
  return {
    ...patternExplanation,
    category: predictedCategory,
    certainty: "possible-conflict",
    explanation: `RoBERTa predicted “${predictedCategory}”. The independent explanation component could not confirm a specific explanation for that category, but it identified a possible ${patternExplanation.category} pattern: ${patternExplanation.explanation} This is only an explanation cue and does not change or relabel the RoBERTa prediction.`,
  };
}

function cleanExplanation(sentence) {
  const quantity =
    "(?:\\d+|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)";
  const deadline = new RegExp(
    `\\bwithin\\s+${quantity}\\s+(?:seconds?|minutes?|hours?|days?)\\b`,
    "i"
  ).exec(sentence);
  const trigger = new RegExp(
    `\\bafter\\s+${quantity}\\s+consecutive\\s+[\\w-]+(?:\\s+[\\w-]+){0,2}`,
    "i"
  ).exec(sentence);
  const obligation = /\b(must|shall)\b/i.exec(sentence);
  const condition = /\bif\b(.+?),\s*(?:then\s+)?(.+?)(?:[.!?]|$)/i.exec(
    sentence
  );
  let reason;

  if (deadline) {
    reason = `The requirement gives a measurable deadline (“${deadline[0]}”) for the action.`;
  } else if (trigger) {
    reason = `The trigger is specific and measurable (“${trigger[0]}”).`;
  } else if (condition) {
    reason = `The sentence states a condition (“${condition[1].trim()}”) and the resulting action (“${condition[2].trim()}”).`;
  } else if (obligation) {
    reason = `The modal “${obligation[1]}” states an obligation in this SRS requirement, and the sentence specifies the required action.`;
  } else {
    reason = `The wording states one direct requirement (“${sentence}”), and the explanation checks found no supported alternate word sense, competing phrase attachment, or unclear reference.`;
  }

  return {
    category: "Clean",
    certainty: "clear",
    ambiguousParts: [],
    explanation: `RoBERTa classified this sentence as Clean. ${reason} The independent checks found no supported competing word sense, phrase attachment, or unclear reference. This is not a guarantee that every possible ambiguity has been ruled out.`,
    possibleInterpretations: [],
    suggestedCorrections: [],
  };
}

export function generateSentenceExplanation(sentence, predictedCategory) {
  if (predictedCategory === "Clean") {
    const possibleConcern = [
      lexicalExplanation,
      syntacticExplanation,
      semanticExplanation,
      syntaxExplanation,
      pragmaticExplanation,
    ]
      .map((explain) => explain(sentence))
      .find(Boolean);

    if (possibleConcern) {
      return possibleConflictExplanation("Clean", possibleConcern);
    }

    return cleanExplanation(sentence);
  }

  const explain = explanationForCategory[predictedCategory];
  const categoryExplanation = explain?.(sentence);
  if (categoryExplanation) return categoryExplanation;

  const possibleConcern = Object.entries(explanationForCategory)
    .filter(([category]) => category !== predictedCategory)
    .map(([, explainOtherCategory]) => explainOtherCategory(sentence))
    .find(Boolean);

  return possibleConcern
    ? possibleConflictExplanation(predictedCategory, possibleConcern)
    : uncertainExplanation(sentence, predictedCategory);
}

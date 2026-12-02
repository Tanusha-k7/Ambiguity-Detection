import assert from "node:assert/strict";
import test from "node:test";
import { generateSentenceExplanation } from "../src/utils/sentenceExplanation.js";

test("explains a recognized lexical ambiguity and highlights its word", () => {
  const sentence = "The port shall remain available.";
  const explanation = generateSentenceExplanation(
    sentence,
    "Lexical ambiguity"
  );

  assert.equal(explanation.certainty, "supported");
  assert.equal(explanation.ambiguousParts[0].text, "port");
  assert.equal(sentence.slice(explanation.ambiguousParts[0].start, explanation.ambiguousParts[0].end), "port");
  assert.equal(explanation.possibleInterpretations.length, 2);
  assert.equal(explanation.suggestedCorrections.length, 2);
  assert.match(explanation.suggestedCorrections[0], /network port/);
  assert.match(explanation.suggestedCorrections[1], /harbor/);
});

test("explains a prepositional-phrase attachment ambiguity", () => {
  const explanation = generateSentenceExplanation(
    "I saw the man with the telescope.",
    "Syntactic ambiguity"
  );

  assert.equal(explanation.ambiguousParts[0].text, "with the telescope");
  assert.equal(explanation.possibleInterpretations.length, 2);
  assert.match(explanation.possibleInterpretations[0], /used the telescope/i);
});

test("explains an unclear pronoun reference without mixing rule results", () => {
  const explanation = generateSentenceExplanation(
    "The reviewer sends the manager the updated file after they approve it.",
    "Semantic ambiguity"
  );

  assert.equal(explanation.ambiguousParts[0].text, "they");
  assert.match(explanation.explanation, /reviewer.*manager/i);
  assert.equal(explanation.suggestedCorrections.length, 2);
});

test("distinguishes permission from possibility for a contextual modal", () => {
  const explanation = generateSentenceExplanation(
    "The system may email the account owner.",
    "Pragmatic ambiguity"
  );

  assert.equal(explanation.ambiguousParts[0].text, "may");
  assert.equal(explanation.possibleInterpretations.length, 2);
  assert.match(explanation.suggestedCorrections[0], /authorized to email/i);
  assert.match(explanation.possibleInterpretations[1], /that the system will/i);
});

test("explains Syntax form errors without treating them as attachment ambiguity", () => {
  const explanation = generateSentenceExplanation(
    "The application must displays the confirmation.",
    "Syntax ambiguity"
  );

  assert.equal(explanation.certainty, "limited");
  assert.equal(explanation.ambiguousParts[0].text, "must displays");
  assert.match(explanation.explanation, /does not.*establish two distinct meanings/i);
  assert.match(explanation.suggestedCorrections[0], /must display/);
});

test("explains why a Clean sentence has no identified competing reading", () => {
  const explanation = generateSentenceExplanation(
    "Lock the account after five consecutive failed sign-in attempts.",
    "Clean"
  );

  assert.equal(explanation.certainty, "clear");
  assert.deepEqual(explanation.ambiguousParts, []);
  assert.match(explanation.explanation, /trigger is specific and measurable/i);
  assert.deepEqual(explanation.suggestedCorrections, []);
});

test("explains the clear obligation expressed by a Clean SRS modal", () => {
  const explanation = generateSentenceExplanation(
    "The account must remain locked.",
    "Clean"
  );

  assert.equal(explanation.certainty, "clear");
  assert.match(explanation.explanation, /must.*states an obligation/i);
});

test("reports uncertainty rather than inventing an explanation", () => {
  const explanation = generateSentenceExplanation(
    "The request shall be handled appropriately.",
    "Syntactic ambiguity"
  );

  assert.equal(explanation.certainty, "uncertain");
  assert.deepEqual(explanation.ambiguousParts, []);
  assert.match(explanation.explanation, /could not confidently isolate/i);
  assert.deepEqual(explanation.possibleInterpretations, []);
  assert.deepEqual(explanation.suggestedCorrections, []);
});

test("keeps RoBERTa Clean while exposing a separate possible pattern conflict", () => {
  const explanation = generateSentenceExplanation(
    "I saw the man with the telescope.",
    "Clean"
  );

  assert.equal(explanation.category, "Clean");
  assert.equal(explanation.certainty, "possible-conflict");
  assert.match(explanation.explanation, /does not change or relabel/i);
});

test("shows a supported alternate pattern without relabeling RoBERTa output", () => {
  const explanation = generateSentenceExplanation(
    "I saw the man with the telescope.",
    "Pragmatic ambiguity"
  );

  assert.equal(explanation.category, "Pragmatic ambiguity");
  assert.equal(explanation.certainty, "possible-conflict");
  assert.equal(explanation.ambiguousParts[0].text, "with the telescope");
  assert.match(explanation.explanation, /possible Syntactic ambiguity pattern/i);
  assert.match(explanation.explanation, /does not change or relabel/i);
});

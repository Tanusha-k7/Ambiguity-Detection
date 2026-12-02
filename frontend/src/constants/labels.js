export const LABELS = [
  {
    id: 0,
    name: "Lexical ambiguity",
    color: "#eab308",
    background: "#fefce8",
    textColor: "#713f12",
    description: "A word or phrase has more than one possible meaning.",
    example: "The port shall remain available.",
    note: "“Port” could mean a network connection or a harbor.",
  },
  {
    id: 1,
    name: "Syntactic ambiguity",
    color: "#f97316",
    background: "#fff7ed",
    textColor: "#7c2d12",
    description: "Sentence structure allows more than one interpretation.",
    example: "Show the report to the user with a warning.",
    note: "It is unclear whether the user or the report has the warning.",
  },
  {
    id: 2,
    name: "Semantic ambiguity",
    color: "#a855f7",
    background: "#fdf4ff",
    textColor: "#581c87",
    description: "Meaning or reference is unclear in context.",
    example: "The reviewer sends the manager the updated file after they approve it.",
    note: "“They” and “it” may refer to more than one thing.",
  },
  {
    id: 3,
    name: "Syntax ambiguity",
    color: "#fb923c",
    background: "#fff7ed",
    textColor: "#7c2d12",
    description: "A grammatical or structural issue can cause misinterpretation.",
    example: "The application must displays the confirmation.",
    note: "The verb form is grammatically inconsistent.",
  },
  {
    id: 4,
    name: "Pragmatic ambiguity",
    color: "#f43f5e",
    background: "#fff1f2",
    textColor: "#881337",
    description: "Intent depends on context or unstated expectations.",
    example: "The system may email the account owner.",
    note: "“May” could express permission or possibility.",
  },
  {
    id: 5,
    name: "Clean",
    color: "#22c55e",
    background: "#f0fdf4",
    textColor: "#14532d",
    description: "The requirement is specific and has one clear interpretation.",
    example: "Lock the account after five consecutive failed sign-in attempts.",
    note: "The trigger and action are explicitly stated.",
  },
];

export const LABEL_NAMES = LABELS.map(({ name }) => name);

export const LABELS_BY_NAME = Object.fromEntries(
  LABELS.map((label) => [label.name, label])
);

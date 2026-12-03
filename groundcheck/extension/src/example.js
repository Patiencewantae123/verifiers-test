// A short worked example for first-time users. The answer has two supported sentences and three
// with planted errors: a wrong number, a wrong date and building, and a claim the source never makes.
export const EXAMPLE = {
  source:
    "The Eiffel Tower is a wrought-iron lattice tower on the Champ de Mars in Paris, France. It is named after " +
    "the engineer Gustave Eiffel, whose company designed and built the tower from 1887 to 1889. It served as the " +
    "entrance arch to the 1889 World's Fair. The tower is 330 metres tall, about the same height as an 81-storey " +
    "building. It was the tallest man-made structure in the world until the Chrysler Building in New York City " +
    "was finished in 1930.",
  answer:
    "The Eiffel Tower stands on the Champ de Mars in Paris. It was built between 1887 and 1889 by Gustave " +
    "Eiffel's company. The tower is 300 metres tall. It remained the world's tallest structure until 1950, when " +
    "the Empire State Building overtook it. Its design was chosen in a public vote by the people of Paris.",
};

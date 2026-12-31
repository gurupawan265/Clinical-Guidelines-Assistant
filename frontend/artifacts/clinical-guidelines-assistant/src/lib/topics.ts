export interface TopicItem {
  id: string;
  label: string;
  backendTopic: string;
  prompt: string;
  featured?: boolean;
  legacySupported?: boolean;
}

export interface TopicCategory {
  id: string;
  category: string;
  topics: TopicItem[];
}

export const LEGACY_SUPPORTED_TOPICS = [
  'Asthma',
  'COPD',
  'Dengue',
  'Diabetes',
  'Hypertension',
  'Tuberculosis',
] as const;

/**
 * Curated medical topics matching the 36 indexed guidelines in the backend corpus.
 * `legacySupported` identifies the 6 WHO guidelines active in standard `legacy` retrieval mode.
 */
export const topicCategories: TopicCategory[] = [
  {
    id: 'respiratory',
    category: 'Respiratory',
    topics: [
      { id: 'who_asthma', label: 'Asthma', backendTopic: 'Asthma', prompt: 'What are common symptoms of asthma?', featured: true, legacySupported: true },
      { id: 'who_copd', label: 'COPD', backendTopic: 'COPD', prompt: 'How is chronic obstructive pulmonary disease (COPD) diagnosed?', featured: true, legacySupported: true },
      { id: 'who_pneumonia', label: 'Pneumonia', backendTopic: 'Pneumonia', prompt: 'What causes pneumonia in children and how is it prevented?', featured: true },
      { id: 'who_covid19', label: 'COVID-19', backendTopic: 'COVID-19', prompt: 'What are common symptoms of COVID-19?' },
      { id: 'who_influenza', label: 'Influenza', backendTopic: 'Influenza', prompt: 'How is seasonal influenza prevented and managed?' },
      { id: 'medlineplus_sleep_apnea', label: 'Sleep Apnea', backendTopic: 'Sleep Apnea', prompt: 'What are common symptoms and treatments for sleep apnea?' },
    ],
  },
  {
    id: 'cardiovascular',
    category: 'Cardiovascular',
    topics: [
      { id: 'who_hypertension', label: 'Hypertension', backendTopic: 'Hypertension', prompt: 'What is hypertension and how is it managed?', featured: true, legacySupported: true },
      { id: 'medlineplus_heart_attack', label: 'Heart Attack', backendTopic: 'Heart Attack', prompt: 'What are common warning signs of a heart attack?', featured: true },
      { id: 'medlineplus_stroke', label: 'Stroke', backendTopic: 'Stroke', prompt: 'What are common warning signs and risk factors for stroke?', featured: true },
      { id: 'medlineplus_coronary_artery_disease', label: 'Coronary Artery Disease', backendTopic: 'Coronary Artery Disease', prompt: 'What causes coronary artery disease?' },
      { id: 'medlineplus_heart_failure', label: 'Heart Failure', backendTopic: 'Heart Failure', prompt: 'What are common symptoms of heart failure?' },
      { id: 'who_cardiovascular', label: 'Cardiovascular Diseases', backendTopic: 'Cardiovascular Diseases', prompt: 'How can cardiovascular diseases be prevented?' },
    ],
  },
  {
    id: 'general-metabolic',
    category: 'Metabolic & General Health',
    topics: [
      { id: 'who_diabetes', label: 'Diabetes', backendTopic: 'Diabetes', prompt: 'What are common symptoms of diabetes?', featured: true, legacySupported: true },
      { id: 'who_anaemia', label: 'Anemia', backendTopic: 'Anemia', prompt: 'What are common symptoms and causes of anemia?', featured: true },
      { id: 'who_healthy_diet', label: 'Nutrition & Preventive Care', backendTopic: 'Nutrition and Preventive Care', prompt: 'What does WHO recommend for a healthy diet?', featured: true },
      { id: 'who_obesity', label: 'Obesity', backendTopic: 'Obesity', prompt: 'What health risks are associated with obesity?' },
    ],
  },
  {
    id: 'infectious',
    category: 'Infectious Diseases',
    topics: [
      { id: 'who_dengue', label: 'Dengue', backendTopic: 'Dengue', prompt: 'How is dengue virus transmitted?', featured: true, legacySupported: true },
      { id: 'who_tuberculosis', label: 'Tuberculosis', backendTopic: 'Tuberculosis', prompt: 'What are common symptoms of tuberculosis?', featured: true, legacySupported: true },
      { id: 'who_malaria', label: 'Malaria', backendTopic: 'Malaria', prompt: 'How is malaria transmitted and prevented?', featured: true },
      { id: 'who_typhoid', label: 'Typhoid Fever', backendTopic: 'Typhoid Fever', prompt: 'What are common symptoms of typhoid fever?' },
      { id: 'who_hepatitis_b', label: 'Hepatitis B', backendTopic: 'Hepatitis B', prompt: 'How is hepatitis B transmitted and prevented?' },
      { id: 'who_hepatitis_c', label: 'Hepatitis C', backendTopic: 'Hepatitis C', prompt: 'What are common treatments for hepatitis C?' },
      { id: 'who_hiv', label: 'HIV/AIDS', backendTopic: 'HIV/AIDS', prompt: 'How is HIV transmitted and treated?' },
    ],
  },
  {
    id: 'kidney',
    category: 'Kidney Health',
    topics: [
      { id: 'niddk_chronic_kidney_disease', label: 'Chronic Kidney Disease', backendTopic: 'Chronic Kidney Disease', prompt: 'What are common symptoms and tests for chronic kidney disease?' },
      { id: 'niddk_diabetic_kidney_disease', label: 'Diabetic Kidney Disease', backendTopic: 'Diabetic Kidney Disease', prompt: 'How does diabetes affect kidney health?' },
      { id: 'medlineplus_kidney_failure', label: 'Kidney Failure', backendTopic: 'Acute Kidney Injury and Kidney Failure', prompt: 'What causes acute kidney injury and kidney failure?' },
    ],
  },
  {
    id: 'digestive',
    category: 'Digestive Health',
    topics: [
      { id: 'niddk_gerd', label: 'GERD (Acid Reflux)', backendTopic: 'GERD', prompt: 'What are common symptoms and management of GERD?' },
      { id: 'niddk_peptic_ulcers', label: 'Peptic Ulcers', backendTopic: 'Peptic Ulcers', prompt: 'What causes peptic ulcers?' },
      { id: 'medlineplus_fatty_liver_disease', label: 'Fatty Liver Disease', backendTopic: 'Fatty Liver Disease', prompt: 'What causes fatty liver disease?' },
    ],
  },
  {
    id: 'neurological',
    category: 'Neurological',
    topics: [
      { id: 'medlineplus_migraine', label: 'Migraine', backendTopic: 'Migraine', prompt: 'What are common triggers and symptoms of migraine?' },
      { id: 'who_epilepsy', label: 'Epilepsy', backendTopic: 'Epilepsy', prompt: 'What causes epilepsy and how is it managed?' },
      { id: 'who_dementia', label: "Dementia & Alzheimer's", backendTopic: "Dementia and Alzheimer's", prompt: 'What are common early signs of dementia?' },
      { id: 'who_parkinsons', label: "Parkinson's Disease", backendTopic: "Parkinson's Disease", prompt: "What are common symptoms of Parkinson's disease?" },
    ],
  },
  {
    id: 'musculoskeletal',
    category: 'Musculoskeletal',
    topics: [
      { id: 'who_osteoarthritis', label: 'Osteoarthritis', backendTopic: 'Osteoarthritis', prompt: 'What are common symptoms and management of osteoarthritis?' },
      { id: 'medlineplus_rheumatoid_arthritis', label: 'Rheumatoid Arthritis', backendTopic: 'Rheumatoid Arthritis', prompt: 'What are common symptoms of rheumatoid arthritis?' },
      { id: 'medlineplus_osteoporosis', label: 'Osteoporosis', backendTopic: 'Osteoporosis', prompt: 'What increases the risk of osteoporosis?' },
    ],
  },
];

/** Filters all 8 curated categories down to topics currently supported by the backend. */
export function filterCategoriesBySupportedTopics(
  supportedTopics?: readonly string[] | null,
): TopicCategory[] {
  const allowed = new Set(
    supportedTopics && supportedTopics.length > 0 ? supportedTopics : LEGACY_SUPPORTED_TOPICS,
  );
  return topicCategories.map((category) => ({
    ...category,
    topics: category.topics.filter((topic) => allowed.has(topic.backendTopic)),
  }));
}

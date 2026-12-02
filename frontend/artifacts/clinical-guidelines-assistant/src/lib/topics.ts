export interface TopicItem {
  id: string;
  label: string;
  prompt: string;
  featured?: boolean;
}

export interface TopicCategory {
  id: string;
  category: string;
  topics: TopicItem[];
}

/**
 * Curated medical topics matching the 36 indexed guidelines in the backend corpus.
 * Initial collapsed view highlights the `featured` subset inside the first 4 categories.
 */
export const topicCategories: TopicCategory[] = [
  {
    id: 'respiratory',
    category: 'Respiratory',
    topics: [
      { id: 'who_asthma', label: 'Asthma', prompt: 'What are common symptoms of asthma?', featured: true },
      { id: 'who_copd', label: 'COPD', prompt: 'How is chronic obstructive pulmonary disease (COPD) diagnosed?', featured: true },
      { id: 'who_pneumonia', label: 'Pneumonia', prompt: 'What causes pneumonia in children and how is it prevented?', featured: true },
      { id: 'who_covid19', label: 'COVID-19', prompt: 'What are common symptoms of COVID-19?' },
      { id: 'who_influenza', label: 'Influenza', prompt: 'How is seasonal influenza prevented and managed?' },
      { id: 'medlineplus_sleep_apnea', label: 'Sleep Apnea', prompt: 'What are common symptoms and treatments for sleep apnea?' },
    ],
  },
  {
    id: 'cardiovascular',
    category: 'Cardiovascular',
    topics: [
      { id: 'who_hypertension', label: 'Hypertension', prompt: 'What is hypertension and how is it managed?', featured: true },
      { id: 'medlineplus_heart_attack', label: 'Heart Attack', prompt: 'What are common warning signs of a heart attack?', featured: true },
      { id: 'medlineplus_stroke', label: 'Stroke', prompt: 'What are common warning signs and risk factors for stroke?', featured: true },
      { id: 'medlineplus_coronary_artery_disease', label: 'Coronary Artery Disease', prompt: 'What causes coronary artery disease?' },
      { id: 'medlineplus_heart_failure', label: 'Heart Failure', prompt: 'What are common symptoms of heart failure?' },
      { id: 'who_cardiovascular', label: 'Cardiovascular Diseases', prompt: 'How can cardiovascular diseases be prevented?' },
    ],
  },
  {
    id: 'general-metabolic',
    category: 'Metabolic & General Health',
    topics: [
      { id: 'who_diabetes', label: 'Diabetes', prompt: 'What are common symptoms of diabetes?', featured: true },
      { id: 'who_anaemia', label: 'Anemia', prompt: 'What are common symptoms and causes of anemia?', featured: true },
      { id: 'who_healthy_diet', label: 'Nutrition & Preventive Care', prompt: 'What does WHO recommend for a healthy diet?', featured: true },
      { id: 'who_obesity', label: 'Obesity', prompt: 'What health risks are associated with obesity?' },
    ],
  },
  {
    id: 'infectious',
    category: 'Infectious Diseases',
    topics: [
      { id: 'who_dengue', label: 'Dengue', prompt: 'How is dengue virus transmitted?', featured: true },
      { id: 'who_tuberculosis', label: 'Tuberculosis', prompt: 'What are common symptoms of tuberculosis?', featured: true },
      { id: 'who_malaria', label: 'Malaria', prompt: 'How is malaria transmitted and prevented?', featured: true },
      { id: 'who_typhoid', label: 'Typhoid Fever', prompt: 'What are common symptoms of typhoid fever?' },
      { id: 'who_hepatitis_b', label: 'Hepatitis B', prompt: 'How is hepatitis B transmitted and prevented?' },
      { id: 'who_hepatitis_c', label: 'Hepatitis C', prompt: 'What are common treatments for hepatitis C?' },
      { id: 'who_hiv', label: 'HIV/AIDS', prompt: 'How is HIV transmitted and treated?' },
    ],
  },
  {
    id: 'kidney',
    category: 'Kidney Health',
    topics: [
      { id: 'niddk_chronic_kidney_disease', label: 'Chronic Kidney Disease', prompt: 'What are common symptoms and tests for chronic kidney disease?' },
      { id: 'niddk_diabetic_kidney_disease', label: 'Diabetic Kidney Disease', prompt: 'How does diabetes affect kidney health?' },
      { id: 'medlineplus_kidney_failure', label: 'Kidney Failure', prompt: 'What causes acute kidney injury and kidney failure?' },
    ],
  },
  {
    id: 'digestive',
    category: 'Digestive Health',
    topics: [
      { id: 'niddk_gerd', label: 'GERD (Acid Reflux)', prompt: 'What are common symptoms and management of GERD?' },
      { id: 'niddk_peptic_ulcers', label: 'Peptic Ulcers', prompt: 'What causes peptic ulcers?' },
      { id: 'medlineplus_fatty_liver_disease', label: 'Fatty Liver Disease', prompt: 'What causes fatty liver disease?' },
    ],
  },
  {
    id: 'neurological',
    category: 'Neurological',
    topics: [
      { id: 'medlineplus_migraine', label: 'Migraine', prompt: 'What are common triggers and symptoms of migraine?' },
      { id: 'who_epilepsy', label: 'Epilepsy', prompt: 'What causes epilepsy and how is it managed?' },
      { id: 'who_dementia', label: "Dementia & Alzheimer's", prompt: 'What are common early signs of dementia?' },
      { id: 'who_parkinsons', label: "Parkinson's Disease", prompt: "What are common symptoms of Parkinson's disease?" },
    ],
  },
  {
    id: 'musculoskeletal',
    category: 'Musculoskeletal',
    topics: [
      { id: 'who_osteoarthritis', label: 'Osteoarthritis', prompt: 'What are common symptoms and management of osteoarthritis?' },
      { id: 'medlineplus_rheumatoid_arthritis', label: 'Rheumatoid Arthritis', prompt: 'What are common symptoms of rheumatoid arthritis?' },
      { id: 'medlineplus_osteoporosis', label: 'Osteoporosis', prompt: 'What increases the risk of osteoporosis?' },
    ],
  },
];

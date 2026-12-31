export interface SpecialistCategory {
  category_id: string;
  category: string;
  specialist: string;
  description: string;
}

export const SPECIALIST_BY_CATEGORY: Record<string, SpecialistCategory> = {
  respiratory: {
    category_id: 'respiratory',
    category: 'Respiratory',
    specialist: 'Pulmonologist',
    description: 'Lung and airway conditions including asthma, COPD, pneumonia, and sleep apnea.',
  },
  cardiovascular: {
    category_id: 'cardiovascular',
    category: 'Cardiovascular',
    specialist: 'Cardiologist',
    description: 'Heart and blood-vessel conditions such as hypertension, coronary artery disease, and heart failure.',
  },
  'general-metabolic': {
    category_id: 'general-metabolic',
    category: 'Metabolic & General Health',
    specialist: 'Endocrinologist',
    description: 'Metabolic, endocrine, and preventive health topics including diabetes, anemia, obesity, and nutrition.',
  },
  infectious: {
    category_id: 'infectious',
    category: 'Infectious Diseases',
    specialist: 'Infectious Disease Specialist',
    description: 'Viral, bacterial, and parasitic infections such as dengue, tuberculosis, malaria, and hepatitis.',
  },
  kidney: {
    category_id: 'kidney',
    category: 'Kidney Health',
    specialist: 'Nephrologist',
    description: 'Kidney function and renal conditions including chronic kidney disease and acute kidney injury.',
  },
  digestive: {
    category_id: 'digestive',
    category: 'Digestive Health',
    specialist: 'Gastroenterologist',
    description: 'Digestive tract and liver conditions including GERD, peptic ulcers, and fatty liver disease.',
  },
  neurological: {
    category_id: 'neurological',
    category: 'Neurological',
    specialist: 'Neurologist',
    description: "Brain and nervous system conditions including migraine, epilepsy, dementia, and Parkinson's disease.",
  },
  musculoskeletal: {
    category_id: 'musculoskeletal',
    category: 'Musculoskeletal',
    specialist: 'Rheumatologist',
    description: 'Joint and bone conditions including osteoarthritis, rheumatoid arthritis, and osteoporosis.',
  },
};

export const SPECIALIST_LIST: SpecialistCategory[] = Object.values(SPECIALIST_BY_CATEGORY);

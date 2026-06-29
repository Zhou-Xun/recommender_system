import { clsx, type ClassValue } from 'clsx'
import { twMerge } from 'tailwind-merge'

export function cn(...inputs: ClassValue[]) {
  return twMerge(clsx(inputs))
}

export const CATEGORY_LABELS: Record<string, string> = {
  'collaborative-filtering': '协同过滤',
  'matrix-factorization': '矩阵分解',
  'ctr-ranking': 'CTR 排序',
  'feature-crossing': '特征交叉',
  'neural-cf': '神经协同过滤',
  baselines: '基线方法',
  retrieval: '召回',
  sequential: '序列推荐',
  graph: '图推荐',
  reranking: '重排与探索',
  'advanced-topics': '前沿专题',
}

export const DIFFICULTY_LABELS: Record<string, string> = {
  beginner: '入门',
  intermediate: '进阶',
  advanced: '高级',
  expert: '专家',
}

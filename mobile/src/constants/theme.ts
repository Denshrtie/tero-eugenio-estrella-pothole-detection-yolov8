import '@/global.css';

import { Platform } from 'react-native';

export const ThemeTokens = {
  background: '#07110E',
  backgroundGradientTop: '#0B1F19',
  card: '#101F1A',
  cardBorder: '#1E3A30',
  cardRadius: 24,
  elevated: '#13241E',
  secondaryBorder: '#2A4A3E',
  primary: '#4FE3B5', // mint
  primaryDark: '#06130E', // text for filled primary buttons
  accent: '#FFB347', // amber
  destructive: '#FF9B7A', // delete icons
  text: '#EAF5F0',
  textMuted: '#93AEA3',
  tagBg: '#17352B',
  tagText: '#4FE3B5',
  tagRadius: 12,
  buttonHeight: 52,
  iconButtonSize: 44,
} as const;

export const Colors = {
  light: {
    text: ThemeTokens.text,
    background: ThemeTokens.background,
    backgroundElement: ThemeTokens.card,
    backgroundSelected: ThemeTokens.elevated,
    textSecondary: ThemeTokens.textMuted,
    primary: ThemeTokens.primary,
    primaryDark: ThemeTokens.primaryDark,
    accent: ThemeTokens.accent,
    danger: ThemeTokens.destructive,
    border: ThemeTokens.cardBorder,
    borderSecondary: ThemeTokens.secondaryBorder,
    success: ThemeTokens.primary,
    tagBg: ThemeTokens.tagBg,
    tagText: ThemeTokens.tagText,
  },
  dark: {
    text: ThemeTokens.text,
    background: ThemeTokens.background,
    backgroundElement: ThemeTokens.card,
    backgroundSelected: ThemeTokens.elevated,
    textSecondary: ThemeTokens.textMuted,
    primary: ThemeTokens.primary,
    primaryDark: ThemeTokens.primaryDark,
    accent: ThemeTokens.accent,
    danger: ThemeTokens.destructive,
    border: ThemeTokens.cardBorder,
    borderSecondary: ThemeTokens.secondaryBorder,
    success: ThemeTokens.primary,
    tagBg: ThemeTokens.tagBg,
    tagText: ThemeTokens.tagText,
  },
} as const;

export type ThemeColor = keyof typeof Colors.light;

export const Fonts = Platform.select({
  ios: {
    regular: 'System',
    medium: 'System',
    bold: 'System',
    mono: 'Courier',
  },
  default: {
    regular: 'sans-serif',
    medium: 'sans-serif-medium',
    bold: 'sans-serif',
    mono: 'monospace',
  },
});

export const Typography = {
  heading: {
    fontFamily: Platform.select({
      ios: 'SpaceGrotesk-Bold',
      android: 'SpaceGrotesk_700Bold',
      default: 'sans-serif',
    }),
    ...Platform.select({
      android: { includeFontPadding: false },
      default: { fontWeight: '700' as const },
    }),
  },
  headingSemiBold: {
    fontFamily: Platform.select({
      ios: 'SpaceGrotesk-SemiBold',
      android: 'SpaceGrotesk_600SemiBold',
      default: 'sans-serif',
    }),
    ...Platform.select({
      android: { includeFontPadding: false },
      default: { fontWeight: '600' as const },
    }),
  },
  body: {
    fontFamily: Platform.select({
      ios: 'Inter-Regular',
      android: 'Inter_400Regular',
      default: 'sans-serif',
    }),
    ...Platform.select({
      android: { includeFontPadding: false },
      default: {},
    }),
  },
  bodyMedium: {
    fontFamily: Platform.select({
      ios: 'Inter-Medium',
      android: 'Inter_500Medium',
      default: 'sans-serif',
    }),
    ...Platform.select({
      android: { includeFontPadding: false },
      default: { fontWeight: '500' as const },
    }),
  },
  bodySemiBold: {
    fontFamily: Platform.select({
      ios: 'Inter-SemiBold',
      android: 'Inter_600SemiBold',
      default: 'sans-serif',
    }),
    ...Platform.select({
      android: { includeFontPadding: false },
      default: { fontWeight: '600' as const },
    }),
  },
};

export const Spacing = {
  half: 2,
  one: 4,
  two: 8,
  three: 12,
  four: 16,
  five: 20,
  six: 24,
  scale4: 4,
  scale8: 8,
  scale12: 12,
  scale16: 16,
  scale20: 20,
  scale24: 24,
} as const;

export const BottomTabInset = Platform.select({ ios: 50, android: 80 }) ?? 0;
export const MaxContentWidth = 800;

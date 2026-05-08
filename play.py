import pygame
pygame.init()
pygame.mixer.init()
pygame.mixer.music.load("generated_music.mid")
pygame.mixer.music.play()
print("Playing... press Enter to stop")
input()
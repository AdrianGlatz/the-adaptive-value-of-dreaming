import pygame

WINDOW_SIZE = 800


def draw_simulation(simulation, screen):
    cell_size = WINDOW_SIZE // max(simulation.world.width, simulation.world.height)
    for food in simulation.world.foods:
        pygame.draw.rect(
            screen,
            (0, 200, 0),
            (food[0] * cell_size, food[1] * cell_size, cell_size, cell_size),
        )

    for organism in simulation.organisms:
        if not organism.sleeping:
            pygame.draw.rect(
                screen,
                (0, 0, 200),
                (organism.x * cell_size, organism.y * cell_size, cell_size, cell_size),
            )
        else:
            pygame.draw.rect(
                screen,
                (0, 200, 200),
                (organism.x * cell_size, organism.y * cell_size, cell_size, cell_size),
            )

    for predator in simulation.predators:
        pygame.draw.rect(
            screen,
            (200, 0, 0),
            (predator.x * cell_size, predator.y * cell_size, cell_size, cell_size),
        )


def visualize_world(simulation):
    cell_size = WINDOW_SIZE // max(simulation.world.width, simulation.world.height)
    pygame.init()
    screen = pygame.display.set_mode(
        (simulation.world.width * cell_size, simulation.world.height * cell_size)
    )
    pygame.display.set_caption("Organism Simulation")

    running = True
    clock = pygame.time.Clock()
    elapsed = 0
    interval = 1 / 6

    while running:

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

        screen.fill((255, 255, 255))
        draw_simulation(simulation, screen)
        pygame.display.flip()
        dt = clock.tick(60) / 1000.0
        elapsed += dt
        if elapsed >= interval:

            simulation.step(training=False)

            elapsed -= interval

    pygame.quit()

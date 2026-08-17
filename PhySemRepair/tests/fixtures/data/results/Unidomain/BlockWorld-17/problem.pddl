(define (problem problem_name)
       (:domain domain_name)
       (:objects
			block3 red blue robot1 green block4 yellow block2 table1 block1
       )
       (:init
			(on block1 block4)
			(on red block1)
			(hand_free robot1)
			(on yellow red)
			(table table1)
			(on green blue)
			(clear green)
			(on blue yellow)
			(on block4 block3)
			(on_table block2 table1)
			(on block3 block2)
       )
       (:goal
            (and (on green red) (on red blue) (on blue yellow) (on_table yellow table1) (on block1 block2) (on block2 block3) (on block3 block4) (on_table block4 table1) (clear green) (clear block1))
       )
)

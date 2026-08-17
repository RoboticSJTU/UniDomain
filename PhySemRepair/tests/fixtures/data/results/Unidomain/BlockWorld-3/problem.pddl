(define (problem problem_name)
       (:domain domain_name)
       (:objects
			block3 robot1 block4 block6 block7 block2 block5 block8 table1 block1
       )
       (:init
			(on block5 block7)
			(clear block1)
			(on_table block3 table1)
			(hand_free robot1)
			(on block8 block2)
			(on block2 block6)
			(on block6 block4)
			(table table1)
			(on block1 block5)
			(on block4 block3)
			(on block7 block8)
       )
       (:goal
            (and (on block1 block2) (on block2 block3) (on block3 block4) (on block4 block5) (on block5 block6) (on block6 block7) (on block7 block8) (on_table block8 table1) (clear block1))
       )
)
